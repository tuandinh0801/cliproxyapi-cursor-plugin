package main

import (
	"bytes"
	"context"
	"encoding/hex"
	"errors"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const (
	defaultAgentHost   = "https://agentn.global.api5.cursor.sh"
	h2HeaderTimeout    = 15 * time.Second
	h1FallbackDuration = 10 * time.Minute
	agentEndpointTTL   = 10 * time.Minute
	agentFallbackTTL   = 1 * time.Minute
)

type agentEndpointCache struct {
	url    string
	at     time.Time
	listed bool
}

func (p *pluginRuntime) apiBaseURL() string {
	if p.apiBase != "" {
		return strings.TrimRight(p.apiBase, "/")
	}
	return cursorAPI
}

func (p *pluginRuntime) defaultAgentURL() string {
	if p.agentDefaultHost != "" {
		return strings.TrimRight(p.agentDefaultHost, "/")
	}
	return defaultAgentHost
}

func (p *pluginRuntime) setHostProxy(proxyURL string) {
	proxyURL = strings.TrimSpace(proxyURL)
	if proxyURL == "" {
		return
	}
	p.transportMu.Lock()
	p.hostProxy = proxyURL
	p.transportMu.Unlock()
}

func (p *pluginRuntime) setConfigProxy(proxyURL string) {
	proxyURL = strings.TrimSpace(proxyURL)
	p.transportMu.Lock()
	p.configProxy = proxyURL
	p.transportMu.Unlock()
}

func parseProxyFromConfigYAML(raw []byte) string {
	for _, line := range strings.Split(string(raw), "\n") {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		var rest string
		switch {
		case strings.HasPrefix(trimmed, "proxy-url:"):
			rest = strings.TrimSpace(strings.TrimPrefix(trimmed, "proxy-url:"))
		case strings.HasPrefix(trimmed, "proxy_url:"):
			rest = strings.TrimSpace(strings.TrimPrefix(trimmed, "proxy_url:"))
		default:
			continue
		}
		if idx := strings.Index(rest, " #"); idx >= 0 {
			rest = strings.TrimSpace(rest[:idx])
		}
		rest = strings.Trim(rest, `"'`)
		if rest != "" {
			return rest
		}
	}
	return ""
}

func (p *pluginRuntime) resolveProxy(req rpcRequest, stored map[string]any) string {
	for _, candidate := range []string{
		str(stored["proxy_url"]),
		req.AuthAttributes["proxy_url"],
		req.Attributes["proxy_url"],
		str(req.AuthMetadata["proxy_url"]),
		str(req.Metadata["proxy_url"]),
	} {
		if candidate = strings.TrimSpace(candidate); candidate != "" {
			return candidate
		}
	}
	p.transportMu.Lock()
	cfgProxy := p.configProxy
	hostProxy := p.hostProxy
	p.transportMu.Unlock()
	if cfgProxy != "" {
		return cfgProxy
	}
	if reqProxy := strings.TrimSpace(req.Host.ProxyURL); reqProxy != "" {
		return reqProxy
	}
	return hostProxy
}

func (p *pluginRuntime) directClient(proxyURL string) *http.Client {
	proxyURL = strings.TrimSpace(proxyURL)
	p.transportMu.Lock()
	defer p.transportMu.Unlock()
	if c, ok := p.clients[proxyURL]; ok {
		return c
	}
	if p.clientFactory != nil {
		c := p.clientFactory(proxyURL)
		p.clients[proxyURL] = c
		return c
	}
	proxyFn := http.ProxyFromEnvironment
	if proxyURL != "" {
		if parsed, err := url.Parse(proxyURL); err == nil && parsed.Scheme != "" && parsed.Host != "" {
			proxyFn = http.ProxyURL(parsed)
		}
	}
	tr := &http.Transport{
		Proxy:                 proxyFn,
		DialContext:           (&net.Dialer{Timeout: 15 * time.Second, KeepAlive: 30 * time.Second}).DialContext,
		ForceAttemptHTTP2:     true,
		DisableCompression:    true,
		MaxIdleConns:          64,
		MaxIdleConnsPerHost:   16,
		IdleConnTimeout:       90 * time.Second,
		TLSHandshakeTimeout:   10 * time.Second,
		ExpectContinueTimeout: 1 * time.Second,
	}
	c := &http.Client{Transport: tr}
	if len(p.clients) >= 32 {
		for k, old := range p.clients {
			old.CloseIdleConnections()
			delete(p.clients, k)
		}
	}
	p.clients[proxyURL] = c
	return c
}

func (p *pluginRuntime) closeDirectClients() {
	p.transportMu.Lock()
	defer p.transportMu.Unlock()
	for _, c := range p.clients {
		c.CloseIdleConnections()
	}
}

func (p *pluginRuntime) h1FallbackActive(baseURL, proxyURL string) bool {
	p.transportMu.Lock()
	until := p.h1FallbackUntil[proxyURL+"|"+baseURL]
	p.transportMu.Unlock()
	return p.now().Before(until)
}

func (p *pluginRuntime) markH1Fallback(baseURL, proxyURL string) {
	p.transportMu.Lock()
	if len(p.h1FallbackUntil) >= 64 {
		p.h1FallbackUntil = make(map[string]time.Time)
	}
	p.h1FallbackUntil[proxyURL+"|"+baseURL] = p.now().Add(h1FallbackDuration)
	p.transportMu.Unlock()
}

func (p *pluginRuntime) clearH1Fallback(baseURL, proxyURL string) {
	p.transportMu.Lock()
	delete(p.h1FallbackUntil, proxyURL+"|"+baseURL)
	p.transportMu.Unlock()
}

func (p *pluginRuntime) agentBaseURL(ctx context.Context, token, proxyURL string, fresh bool) string {
	key := digest(token)
	now := p.now()
	p.transportMu.Lock()
	cached, ok := p.agentEndpoints[key]
	p.transportMu.Unlock()
	if !fresh && ok {
		ttl := agentFallbackTTL
		if cached.listed {
			ttl = agentEndpointTTL
		}
		if now.Sub(cached.at) < ttl {
			return cached.url
		}
	}
	if !fresh && !ok {
		// Avoid adding a 234ms+ api2.cursor.sh RTT before the first edge dial:
		// immediately use the default global edge and discover asynchronously.
		fallback := p.defaultAgentURL()
		p.transportMu.Lock()
		if _, exists := p.agentEndpoints[key]; !exists {
			p.agentEndpoints[key] = agentEndpointCache{url: fallback, at: now, listed: false}
		}
		p.transportMu.Unlock()
		go func() {
			bgCtx, cancel := context.WithTimeout(p.ctx, 10*time.Second)
			defer cancel()
			_ = p.discoverAgentBaseURL(bgCtx, token, proxyURL)
		}()
		return fallback
	}
	return p.discoverAgentBaseURL(ctx, token, proxyURL)
}

func (p *pluginRuntime) discoverAgentBaseURL(ctx context.Context, token, proxyURL string) string {
	key := digest(token)
	discovered := p.defaultAgentURL()
	listed := false
	reqCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, p.apiBaseURL()+"/aiserver.v1.ServerConfigService/GetServerConfig", strings.NewReader(`{}`))
	if err == nil {
		req.Header = headers(token)
		resp, doErr := p.directClient(proxyURL).Do(req)
		if doErr == nil {
			raw, readErr := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
			_ = resp.Body.Close()
			if readErr == nil && resp.StatusCode >= 200 && resp.StatusCode < 300 {
				if cfg, parseErr := jsonObject(raw); parseErr == nil {
					if rawCfg := object(cfg["agentUrlConfig"]); rawCfg != nil {
						for _, field := range []string{"agentUrl", "agentnUrl"} {
							candidate := strings.TrimSpace(str(rawCfg[field]))
							if strings.HasPrefix(candidate, "https://") || strings.HasPrefix(candidate, "http://") {
								discovered = strings.TrimRight(candidate, "/")
								listed = true
								break
							}
						}
					}
				}
			}
		}
	}
	p.transportMu.Lock()
	if len(p.agentEndpoints) >= 256 {
		p.agentEndpoints = make(map[string]agentEndpointCache)
	}
	p.agentEndpoints[key] = agentEndpointCache{url: discovered, at: p.now(), listed: listed}
	p.transportMu.Unlock()
	return discovered
}

func isRegionalError(err error) bool {
	if err == nil {
		return false
	}
	return containsAny(strings.ToLower(err.Error()), "region")
}

func isH2BlockedError(err error) bool {
	if err == nil {
		return false
	}
	low := strings.ToLower(err.Error())
	if strings.Contains(low, "no answer over http/2") {
		return true
	}
	for _, transient := range []string{"connection refused", "no such host", "network is unreachable", "i/o timeout"} {
		if strings.Contains(low, transient) {
			return false
		}
	}
	return containsAny(low, "h2 is not supported", "alpn", "http2", "protocol error", "unimplemented", "405 method not allowed")
}

func runStreamHeaders(token, requestID, contentType string) http.Header {
	h := headers(token)
	h.Set("Content-Type", contentType)
	h.Set("Accept-Encoding", "identity")
	h.Set("X-Cursor-Streaming", "true")
	h.Set("X-Request-Id", requestID)
	h.Set("X-Cursor-Agent-Allowed-Tools", "mcp_tool_call,get_mcp_tools_tool_call")
	return h
}

func (p *pluginRuntime) runH2(ctx context.Context, client *http.Client, baseURL, token string, first []byte, blobs map[string][]byte, tools []chatTool, estimate int, emit func(runEvent) bool) (err error, answered bool, emitted bool) {
	requestID := randomID()
	pr, pw := io.Pipe()
	hctx, hcancel := context.WithCancel(ctx)
	writerCtx, writerCancel := context.WithCancel(hctx)

	queue := make(chan []byte, 256)
	var queued atomic.Int64
	send := func(data []byte) error {
		if len(data) > maxWireBytes {
			return failure(413, "Cursor outbound frame exceeds the size limit")
		}
		if queued.Add(int64(len(data))) > maxWireBytes {
			queued.Add(-int64(len(data)))
			return failure(503, "Cursor outbound queue limit exceeded")
		}
		select {
		case queue <- data:
			return nil
		case <-writerCtx.Done():
			queued.Add(-int64(len(data)))
			return writerCtx.Err()
		}
	}
	if err := send(first); err != nil {
		writerCancel()
		hcancel()
		_ = pw.Close()
		return err, false, false
	}

	writeErrCh := make(chan error, 1)
	go func() {
		defer pw.Close()
		heartbeat := time.NewTicker(5 * time.Second)
		defer heartbeat.Stop()
		for {
			var data []byte
			fromQueue := false
			select {
			case <-writerCtx.Done():
				return
			case data = <-queue:
				fromQueue = true
			case <-heartbeat.C:
				data = protobuf(nil).bytes(7, nil)
			}
			_, werr := pw.Write(connectFrame(data))
			if fromQueue {
				queued.Add(-int64(len(data)))
			}
			if werr != nil {
				select {
				case writeErrCh <- werr:
				default:
				}
				return
			}
		}
	}()

	reqURL := strings.TrimRight(baseURL, "/") + "/agent.v1.AgentService/Run"
	req, err := http.NewRequestWithContext(hctx, http.MethodPost, reqURL, pr)
	if err != nil {
		writerCancel()
		hcancel()
		_ = pw.Close()
		return failure(502, "%v", err), false, false
	}
	req.Header = runStreamHeaders(token, requestID, "application/connect+proto")
	req.ContentLength = -1

	type headResult struct {
		resp *http.Response
		err  error
	}
	headCh := make(chan headResult, 1)
	go func() {
		resp, doErr := client.Do(req)
		headCh <- headResult{resp: resp, err: doErr}
	}()

	timer := time.NewTimer(h2HeaderTimeout)
	defer timer.Stop()

	var resp *http.Response
	select {
	case <-ctx.Done():
		writerCancel()
		hcancel()
		_ = pw.Close()
		return ctx.Err(), false, false
	case <-timer.C:
		writerCancel()
		hcancel()
		_ = pw.Close()
		return failure(502, "no answer over HTTP/2 in 15s"), false, false
	case hr := <-headCh:
		if hr.err != nil {
			writerCancel()
			hcancel()
			_ = pw.Close()
			if ctx.Err() != nil {
				return ctx.Err(), false, false
			}
			return failure(502, "%v", hr.err), false, false
		}
		resp = hr.resp
	}

	cleanup := func() {
		writerCancel()
		_ = pw.Close()
		hcancel()
		_ = resp.Body.Close()
	}

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		raw, readErr := io.ReadAll(io.LimitReader(resp.Body, maxWireBytes+1))
		cleanup()
		if readErr != nil {
			return readErr, true, false
		}
		if resp.StatusCode == http.StatusMethodNotAllowed {
			return failure(502, "405 method not allowed"), false, false
		}
		return connectError(resp.StatusCode, raw), true, false
	}

	state := runState{tools: tools, blobs: blobs, seen: map[string]string{}, estimate: estimate}
	wrappedEmit := func(ev runEvent) bool {
		if ev.text != "" || ev.reasoning != "" || ev.tool != nil || ev.stop != "" {
			emitted = true
		}
		return emit(ev)
	}
	decErr := state.decode(resp.Body, send, wrappedEmit)
	// Tear down asynchronously if decode succeeded so TurnEnded -> [DONE] never
	// stalls; for errors, cleanup immediately so contexts/sockets close cleanly.
	if decErr == nil {
		go cleanup()
		return nil, true, emitted
	}
	cleanup()
	select {
	case werr := <-writeErrCh:
		if ctx.Err() == nil && !errors.Is(werr, io.ErrClosedPipe) {
			return failure(502, "%v", werr), true, emitted
		}
	default:
	}
	return decErr, true, emitted
}

func (p *pluginRuntime) runH1Direct(ctx context.Context, client *http.Client, baseURL, token string, first []byte, blobs map[string][]byte, tools []chatTool, estimate int, emit func(runEvent) bool) error {
	requestID := randomID()
	runCtx, cancel := context.WithCancel(ctx)

	queue := make(chan []byte, 64)
	var queued atomic.Int64
	send := func(data []byte) error {
		if len(data) > maxWireBytes {
			return failure(413, "Cursor outbound frame exceeds the size limit")
		}
		if queued.Add(int64(len(data))) > maxWireBytes {
			queued.Add(-int64(len(data)))
			return failure(503, "Cursor outbound queue limit exceeded")
		}
		select {
		case queue <- data:
			return nil
		case <-runCtx.Done():
			queued.Add(-int64(len(data)))
			return runCtx.Err()
		}
	}
	if err := send(first); err != nil {
		cancel()
		return err
	}

	apiBase := strings.TrimRight(baseURL, "/")
	var seqMu sync.Mutex
	var seq uint64
	senderError := make(chan error, 1)

	go func() {
		heartbeat := time.NewTicker(5 * time.Second)
		defer heartbeat.Stop()
		for {
			var data []byte
			fromQueue := false
			select {
			case <-runCtx.Done():
				return
			case data = <-queue:
				fromQueue = true
			case <-heartbeat.C:
				data = protobuf(nil).bytes(7, nil)
			}
			seqMu.Lock()
			n := seq
			seq++
			seqMu.Unlock()
			body := protobuf(nil).text(1, hex.EncodeToString(data)).bytes(2, protobuf(nil).text(1, requestID)).uint(3, n)
			req, err := http.NewRequestWithContext(runCtx, http.MethodPost, apiBase+"/aiserver.v1.BidiService/BidiAppend", bytes.NewReader(body))
			if err == nil {
				req.Header = runStreamHeaders(token, requestID, "application/proto")
				var resp *http.Response
				resp, err = client.Do(req)
				if err == nil {
					var raw []byte
					raw, err = io.ReadAll(io.LimitReader(resp.Body, maxWireBytes+1))
					_ = resp.Body.Close()
					if err == nil && len(raw) > maxWireBytes {
						err = failure(502, "Cursor append response exceeds limit")
					}
					if err == nil && (resp.StatusCode < 200 || resp.StatusCode >= 300) {
						err = connectError(resp.StatusCode, raw)
					}
				}
			}
			if fromQueue {
				queued.Add(-int64(len(data)))
			}
			if err != nil {
				select {
				case senderError <- err:
				default:
				}
				cancel()
				return
			}
		}
	}()

	req, err := http.NewRequestWithContext(runCtx, http.MethodPost, apiBase+"/agent.v1.AgentService/RunSSE", bytes.NewReader(connectFrame(protobuf(nil).text(1, requestID))))
	if err != nil {
		cancel()
		return failure(502, "%v", err)
	}
	req.Header = runStreamHeaders(token, requestID, "application/connect+proto")
	resp, err := client.Do(req)
	if err == nil && (resp.StatusCode < 200 || resp.StatusCode >= 300) {
		raw, readErr := io.ReadAll(io.LimitReader(resp.Body, maxWireBytes+1))
		_ = resp.Body.Close()
		if readErr != nil {
			err = readErr
		} else {
			err = connectError(resp.StatusCode, raw)
		}
	}
	if err != nil {
		cancel()
		select {
		case original := <-senderError:
			return original
		default:
			if ctx.Err() != nil {
				return ctx.Err()
			}
			return failure(502, "%v", err)
		}
	}

	state := runState{tools: tools, blobs: blobs, seen: map[string]string{}, estimate: estimate}
	decErr := state.decode(resp.Body, send, emit)
	// Cancel and close asynchronously so TurnEnded -> [DONE] does not wait on
	// trailing BidiAppend calls or body drain.
	go func() {
		cancel()
		_ = resp.Body.Close()
	}()
	if decErr != nil {
		select {
		case original := <-senderError:
			return original
		default:
			return decErr
		}
	}
	return nil
}
