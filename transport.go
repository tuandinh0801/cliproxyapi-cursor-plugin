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
	h2TailDrainTimeout = 5 * time.Second
)

type agentEndpointCache struct {
	url    string
	at     time.Time
	listed bool
}

type h2RunMeta struct {
	authID      string
	tokenDigest string
	cid         string
	model       modelResolution
	toolsHash   string
	baseMsgs    [][]byte
}

type connectFrameMsg struct {
	data []byte
	end  bool
	err  error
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
		HTTP2: &http.HTTP2Config{
			SendPingTimeout: 10 * time.Second,
			PingTimeout:     10 * time.Second,
		},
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

func (p *pluginRuntime) markAgentGlobalOK(token, baseURL string) {
	if baseURL != p.defaultAgentURL() {
		return
	}
	key := digest(token)
	p.transportMu.Lock()
	if !p.regionalRejected[key] {
		p.globalOK[key] = true
	}
	p.transportMu.Unlock()
}

func (p *pluginRuntime) markAgentRegionalRejected(token, baseURL string) {
	if baseURL != p.defaultAgentURL() {
		return
	}
	key := digest(token)
	p.transportMu.Lock()
	p.regionalRejected[key] = true
	delete(p.globalOK, key)
	p.transportMu.Unlock()
}

func (p *pluginRuntime) triggerBackgroundEndpointRefresh(key, token, proxyURL string) {
	p.transportMu.Lock()
	if p.endpointRefreshing[key] {
		p.transportMu.Unlock()
		return
	}
	p.endpointRefreshing[key] = true
	p.transportMu.Unlock()
	go func() {
		defer func() {
			p.transportMu.Lock()
			delete(p.endpointRefreshing, key)
			p.transportMu.Unlock()
		}()
		bgCtx, cancel := context.WithTimeout(p.ctx, 10*time.Second)
		defer cancel()
		_ = p.discoverAgentBaseURL(bgCtx, token, proxyURL)
	}()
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
		// Stale-While-Revalidate: return cached endpoint immediately (0ms stall)
		// and refresh asynchronously in the background.
		p.triggerBackgroundEndpointRefresh(key, token, proxyURL)
		return cached.url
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
		p.triggerBackgroundEndpointRefresh(key, token, proxyURL)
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
						// Prefer agentnUrl (edge H2 endpoint) before legacy agentUrl.
						for _, field := range []string{"agentnUrl", "agentUrl"} {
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
	// Preserve a working global edge if this account succeeded on it and has never
	// been regionally rejected.
	if p.globalOK[key] && !p.regionalRejected[key] {
		discovered = p.defaultAgentURL()
		listed = true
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

func runH2Headers(token, requestID string) http.Header {
	h := headers(token)
	h.Set("Content-Type", "application/connect+proto")
	h.Set("Connect-Content-Encoding", "gzip")
	h.Set("Connect-Accept-Encoding", "gzip")
	h.Set("X-Cursor-Streaming", "true")
	h.Set("X-Request-Id", requestID)
	h.Set("X-Cursor-Agent-Allowed-Tools", "mcp_tool_call,get_mcp_tools_tool_call")
	return h
}

func (p *pluginRuntime) runH2(
	callerCtx context.Context,
	client *http.Client,
	baseURL, token string,
	first []byte,
	blobs map[string][]byte,
	tools []chatTool,
	estimate int,
	meta h2RunMeta,
	emit func(runEvent) bool,
) (err error, answered bool, emitted bool) {
	requestID := randomID()
	pr, pw := io.Pipe()
	// Stream lifetime is bound to runtime context (p.ctx) so it can outlive a
	// single caller turn for parked tool continuations and background tail drain.
	hctx, hcancel := context.WithCancel(p.ctx)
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
			_, werr := pw.Write(connectFrameGzip(data))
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
	req.Header = runH2Headers(token, requestID)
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
	case <-callerCtx.Done():
		writerCancel()
		hcancel()
		_ = pw.Close()
		return callerCtx.Err(), false, false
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
			if callerCtx.Err() != nil {
				return callerCtx.Err(), false, false
			}
			return failure(502, "%v", hr.err), false, false
		}
		resp = hr.resp
	}

	var cleanupOnce sync.Once
	cleanup := func() {
		cleanupOnce.Do(func() {
			writerCancel()
			_ = pw.Close()
			hcancel()
			_ = resp.Body.Close()
		})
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

	// Dedicated frame reader pumps Connect frames continuously so parked sessions
	// can answer KvServerMessage / detect EOF without blocking on resumeCh.
	frameCh := make(chan connectFrameMsg, 16)
	go func() {
		defer close(frameCh)
		for {
			data, end, rerr := readConnectFrame(resp.Body)
			select {
			case frameCh <- connectFrameMsg{data: data, end: end, err: rerr}:
			case <-hctx.Done():
				return
			}
			if rerr != nil || end {
				return
			}
		}
	}()

	state := &runState{tools: tools, blobs: blobs, seen: map[string]string{}, estimate: estimate}
	wrappedEmit := func(ev runEvent) bool {
		if ev.text != "" || ev.reasoning != "" || ev.tool != nil || ev.stop != "" {
			emitted = true
		}
		return emit(ev)
	}

	outcome, decErr := p.driveH2Step(callerCtx, hctx, frameCh, send, state, wrappedEmit)
	if decErr != nil {
		cleanup()
		select {
		case werr := <-writeErrCh:
			if callerCtx.Err() == nil && !errors.Is(werr, io.ErrClosedPipe) {
				return failure(502, "%v", werr), true, emitted
			}
		default:
		}
		return decErr, true, emitted
	}

	p.markAgentGlobalOK(token, baseURL)

	switch outcome {
	case stepEarlyTextDone:
		stepText := state.textBuf.String()
		wrappedEmit(state.finished())
		go p.drainH2Tail(hctx, cleanup, frameCh, send, state, meta, stepText)
		return nil, true, emitted

	case stepTurnDone:
		p.saveCheckpointIfEligible(state, meta, state.textBuf.String())
		wrappedEmit(state.finished())
		go cleanup()
		return nil, true, emitted

	case stepToolsReady:
		streamAlive := p.waitToolModelCallUsage(callerCtx, hctx, frameCh, send, state)
		if streamAlive && len(state.pendingExecs) > 0 && p.sessions != nil {
			sess := p.buildParkedSession(meta, state.pendingExecs, hcancel)
			// Register BEFORE emitting stop=tool_calls so an immediate client
			// continuation never races registration.
			if p.sessions.park(sess) {
				wrappedEmit(state.finished())
				go p.runParkedH2(hctx, hcancel, cleanup, frameCh, send, state, meta, sess)
				return nil, true, emitted
			}
		}
		wrappedEmit(state.finished())
		go cleanup()
		return nil, true, emitted

	default:
		wrappedEmit(state.finished())
		go cleanup()
		return nil, true, emitted
	}
}

type stepOutcome int

const (
	stepContinue stepOutcome = iota
	stepTurnDone
	stepEarlyTextDone
	stepToolsReady
)

func (p *pluginRuntime) driveH2Step(
	callerCtx context.Context,
	hctx context.Context,
	frameCh <-chan connectFrameMsg,
	send func([]byte) error,
	st *runState,
	emit func(runEvent) bool,
) (stepOutcome, error) {
	for {
		select {
		case <-callerCtx.Done():
			return stepContinue, callerCtx.Err()
		case <-hctx.Done():
			return stepContinue, hctx.Err()
		case msg, ok := <-frameCh:
			if !ok {
				if st.calls > 0 {
					return stepTurnDone, nil
				}
				return stepContinue, failure(502, "Cursor reply broke off before turn completion")
			}
			outcome, err := st.applyFrame(msg, send, emit, true)
			if err != nil {
				return stepContinue, err
			}
			if outcome != stepContinue {
				return outcome, nil
			}
		}
	}
}

// waitToolModelCallUsage briefly waits after caller-facing tool calls for
// ModelCallCompletedUpdate (f31) while ACKing KV_SET_BLOB so tool turns capture
// real token & cache usage instead of estimates and consume f31 before parking.
// Returns true if the stream is still alive and eligible for parking.
func (p *pluginRuntime) waitToolModelCallUsage(
	callerCtx context.Context,
	hctx context.Context,
	frameCh <-chan connectFrameMsg,
	send func([]byte) error,
	st *runState,
) bool {
	if st.modelCallDone || p.f31ToolWait <= 0 {
		return true
	}
	timer := time.NewTimer(p.f31ToolWait)
	defer timer.Stop()
	for {
		select {
		case <-callerCtx.Done():
			return false
		case <-hctx.Done():
			return false
		case <-timer.C:
			return true
		case msg, ok := <-frameCh:
			if !ok || msg.err != nil || msg.end {
				return false
			}
			if err := st.applyBackgroundFrame(msg.data, send, true); err != nil {
				return false
			}
			if st.modelCallDone {
				return true
			}
		}
	}
}

func (p *pluginRuntime) drainH2Tail(
	hctx context.Context,
	cleanup func(),
	frameCh <-chan connectFrameMsg,
	send func([]byte) error,
	st *runState,
	meta h2RunMeta,
	stepText string,
) {
	defer cleanup()
	timer := time.NewTimer(h2TailDrainTimeout)
	defer timer.Stop()
	for {
		select {
		case <-hctx.Done():
			p.saveCheckpointIfEligible(st, meta, stepText)
			return
		case <-timer.C:
			p.saveCheckpointIfEligible(st, meta, stepText)
			return
		case msg, ok := <-frameCh:
			if !ok || msg.err != nil {
				p.saveCheckpointIfEligible(st, meta, stepText)
				return
			}
			if msg.end {
				p.saveCheckpointIfEligible(st, meta, stepText)
				return
			}
			if err := st.applyBackgroundFrame(msg.data, send, false); err != nil {
				return
			}
			if st.ended {
				p.saveCheckpointIfEligible(st, meta, stepText)
				return
			}
		}
	}
}

func (p *pluginRuntime) saveCheckpointIfEligible(st *runState, meta h2RunMeta, assistantText string) {
	if p.checkpoints == nil || meta.cid == "" || len(st.checkpoint) == 0 || len(meta.baseMsgs) == 0 {
		return
	}
	if st.calls > 0 || strings.TrimSpace(assistantText) == "" {
		return
	}
	p.checkpoints.put(&checkpointEntry{
		authID:            meta.authID,
		tokenDigest:       meta.tokenDigest,
		conversationID:    meta.cid,
		modelID:           meta.model.ID,
		modelMax:          meta.model.Max,
		modelParams:       modelParamsKey(meta.model),
		toolsDigest:       meta.toolsHash,
		inputMsgCount:     len(meta.baseMsgs),
		inputPrefixDigest: messagesDigest(meta.baseMsgs),
		assistantText:     assistantText,
		checkpointRaw:     st.checkpoint,
		blobs:             st.blobs,
	})
}

func (p *pluginRuntime) buildParkedSession(meta h2RunMeta, pending []pendingToolExec, cancel context.CancelFunc) *parkedSession {
	callIDs := make([]string, len(pending))
	byID := make(map[string]pendingToolExec, len(pending))
	for i, exec := range pending {
		callIDs[i] = exec.CallID
		byID[exec.CallID] = exec
	}
	return &parkedSession{
		key:         parkedSessionKey(meta.authID, meta.model.ID, callIDs),
		authID:      meta.authID,
		tokenDigest: meta.tokenDigest,
		modelID:     meta.model.ID,
		modelMax:    meta.model.Max,
		modelParams: modelParamsKey(meta.model),
		toolsDigest: meta.toolsHash,
		baseDigest:  messagesDigest(meta.baseMsgs),
		pending:     append([]pendingToolExec(nil), pending...),
		pendingByID: byID,
		resumeCh:    make(chan *sessionResume, 1),
		cancel:      cancel,
	}
}

func (p *pluginRuntime) runParkedH2(
	hctx context.Context,
	hcancel context.CancelFunc,
	cleanup func(),
	frameCh <-chan connectFrameMsg,
	send func([]byte) error,
	st *runState,
	meta h2RunMeta,
	sess *parkedSession,
) {
	defer cleanup()

	failResume := func(res *sessionResume, err error) {
		if res == nil {
			return
		}
		select {
		case res.events <- runEvent{err: err}:
		case <-res.ctx.Done():
		}
		close(res.events)
	}

	drainRacedResume := func(s *parkedSession) {
		select {
		case raced := <-s.resumeCh:
			failResume(raced, errParkedFallback)
		default:
		}
	}

	for {
		// ---- PARKED PHASE ----
		idleTimer := time.NewTimer(parkedSessionIdleTTL)
		var next *sessionResume
	waitLoop:
		for {
			select {
			case next = <-sess.resumeCh:
				idleTimer.Stop()
				break waitLoop
			case <-idleTimer.C:
				p.sessions.remove(sess)
				drainRacedResume(sess)
				return
			case <-hctx.Done():
				idleTimer.Stop()
				p.sessions.remove(sess)
				drainRacedResume(sess)
				return
			case msg, ok := <-frameCh:
				if !ok || msg.err != nil || msg.end {
					idleTimer.Stop()
					p.sessions.remove(sess)
					drainRacedResume(sess)
					return
				}
				if err := st.applyBackgroundFrame(msg.data, send, false); err != nil {
					idleTimer.Stop()
					p.sessions.remove(sess)
					drainRacedResume(sess)
					return
				}
			}
		}

		// ---- RESUME PHASE: send MCP tool results + stream_close ----
		sendFailed := false
		for _, exec := range sess.pending {
			res, ok := next.results[exec.CallID]
			if !ok {
				sendFailed = true
				break
			}
			if err := send(buildMcpToolResultFrame(exec, res)); err != nil {
				sendFailed = true
				break
			}
			if err := send(buildExecStreamCloseFrame(exec.ExecID)); err != nil {
				sendFailed = true
				break
			}
		}
		if sendFailed {
			failResume(next, errParkedFallback)
			return
		}

		st.resetForNextStep(next.estimate)
		meta.baseMsgs = next.baseMessages
		if next.conversationID != "" {
			meta.cid = next.conversationID
		}

		// ---- ACTIVE PHASE ----
		stepEmitted := false
		emit := func(ev runEvent) bool {
			if ev.text != "" || ev.reasoning != "" || ev.tool != nil || ev.stop != "" {
				stepEmitted = true
			}
			select {
			case next.events <- ev:
				return true
			case <-next.ctx.Done():
				return false
			}
		}

		outcome, decErr := p.driveH2Step(next.ctx, hctx, frameCh, send, st, emit)
		if decErr != nil {
			if !stepEmitted && next.ctx.Err() == nil {
				failResume(next, errParkedFallback)
			} else if next.ctx.Err() == nil {
				failResume(next, decErr)
			} else {
				close(next.events)
			}
			return
		}

		switch outcome {
		case stepEarlyTextDone:
			stepText := st.textBuf.String()
			emit(st.finished())
			close(next.events)
			p.drainH2Tail(hctx, cleanup, frameCh, send, st, meta, stepText)
			return

		case stepTurnDone:
			p.saveCheckpointIfEligible(st, meta, st.textBuf.String())
			emit(st.finished())
			close(next.events)
			return

		case stepToolsReady:
			streamAlive := p.waitToolModelCallUsage(next.ctx, hctx, frameCh, send, st)
			if streamAlive && len(st.pendingExecs) > 0 && p.sessions != nil {
				nextSess := p.buildParkedSession(meta, st.pendingExecs, hcancel)
				if p.sessions.park(nextSess) {
					emit(st.finished())
					close(next.events)
					sess = nextSess
					continue
				}
			}
			emit(st.finished())
			close(next.events)
			return

		default:
			emit(st.finished())
			close(next.events)
			return
		}
	}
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
