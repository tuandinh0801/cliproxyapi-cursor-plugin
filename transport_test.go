package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func newH2TestServer(t *testing.T, handler http.Handler) (*httptest.Server, *atomic.Int32) {
	t.Helper()
	srv := httptest.NewUnstartedServer(handler)
	srv.EnableHTTP2 = true
	var conns atomic.Int32
	srv.Config.ConnState = func(_ net.Conn, st http.ConnState) {
		if st == http.StateNew {
			conns.Add(1)
		}
	}
	srv.StartTLS()
	t.Cleanup(srv.Close)
	return srv, &conns
}

func attachTestServer(p *pluginRuntime, srv *httptest.Server) {
	p.apiBase = srv.URL
	p.agentDefaultHost = srv.URL
	p.clientFactory = func(_ string) *http.Client {
		return srv.Client()
	}
}

func TestPrefetchedBlobsEncodingAndCap(t *testing.T) {
	conv := chatConversation{
		Messages: [][]byte{
			[]byte(`{"role":"system","content":"be brief"}`),
			[]byte(`{"role":"user","content":"hello"}`),
		},
		Last:     "hello",
		Estimate: 10,
	}
	first, blobs := buildRun(conv, nil, modelResolution{ID: "claude-opus-5-5"}, "cid-1")
	outer, err := pbFields(first)
	if err != nil {
		t.Fatal(err)
	}
	runFields, err := pbFields(pbGet(outer, 1).data)
	if err != nil {
		t.Fatal(err)
	}
	prefetched := map[string][]byte{}
	for _, f := range runFields {
		if f.number != 17 {
			continue
		}
		entry, err := pbFields(f.data)
		if err != nil {
			t.Fatal(err)
		}
		id := pbGet(entry, 1)
		val := pbGet(entry, 2)
		if id == nil || len(id.data) != sha256.Size || val == nil {
			t.Fatalf("malformed pre_fetched_blobs entry: %+v", entry)
		}
		sum := sha256.Sum256(val.data)
		if !bytes.Equal(sum[:], id.data) {
			t.Fatalf("pre_fetched_blobs sha256 mismatch")
		}
		prefetched[hex.EncodeToString(id.data)] = val.data
	}
	if len(prefetched) != len(blobs) {
		t.Fatalf("expected %d prefetched blobs, got %d", len(blobs), len(prefetched))
	}
	for k, v := range blobs {
		if !bytes.Equal(prefetched[k], v) {
			t.Fatalf("missing or mismatched prefetched blob %s", k)
		}
	}

	// Verify 4 MiB cap skips oversized blob while still prefetching smaller ones and keeping all in blobs map.
	huge := bytes.Repeat([]byte("A"), maxPrefetchedBlobBytes+1024)
	convCap := chatConversation{
		Messages: [][]byte{huge, []byte(`{"role":"user","content":"small"}`)},
		Last:     "small",
		Estimate: 100,
	}
	firstCap, blobsCap := buildRun(convCap, nil, modelResolution{ID: "claude-opus-5-5"}, "cid-2")
	outerCap, _ := pbFields(firstCap)
	runCap, _ := pbFields(pbGet(outerCap, 1).data)
	totalPrefetched := 0
	countPrefetched := 0
	for _, f := range runCap {
		if f.number != 17 {
			continue
		}
		entry, _ := pbFields(f.data)
		totalPrefetched += len(pbGet(entry, 2).data)
		countPrefetched++
	}
	if totalPrefetched > maxPrefetchedBlobBytes {
		t.Fatalf("prefetched bytes %d exceeded cap %d", totalPrefetched, maxPrefetchedBlobBytes)
	}
	if countPrefetched == 0 || countPrefetched >= len(blobsCap) {
		t.Fatalf("expected partial prefetch with cap, got %d of %d", countPrefetched, len(blobsCap))
	}
	hugeSum := sha256.Sum256(huge)
	if _, ok := blobsCap[hex.EncodeToString(hugeSum[:])]; !ok {
		t.Fatal("oversized blob missing from fallback blobs map")
	}
}

func TestDeterministicConversationID(t *testing.T) {
	req := rpcRequest{AuthID: "cursor-acct-1"}
	turn1 := chatRequest{Messages: []map[string]any{
		{"role": "system", "content": "You are helpful."},
		{"role": "user", "content": "First question"},
	}}
	turn2 := chatRequest{Messages: []map[string]any{
		{"role": "system", "content": "You are helpful."},
		{"role": "user", "content": "First question"},
		{"role": "assistant", "content": "First answer"},
		{"role": "user", "content": "Follow up"},
	}}
	id1 := conversationID(turn1, req, "claude-opus-5-5")
	id2 := conversationID(turn2, req, "claude-opus-5-5")
	if id1 != id2 {
		t.Fatalf("multi-turn deterministic conversation_id drifted: %s vs %s", id1, id2)
	}
	if len(id1) != 36 || id1[14] != '4' {
		t.Fatalf("expected UUIDv4 format, got %s", id1)
	}
	if conversationID(turn1, rpcRequest{AuthID: "cursor-acct-2"}, "claude-opus-5-5") == id1 {
		t.Fatal("different authID produced same conversation_id")
	}
	if conversationID(turn1, req, "gpt-5.4") == id1 {
		t.Fatal("different modelID produced same conversation_id")
	}
	turnDiffSys := chatRequest{Messages: []map[string]any{
		{"role": "system", "content": "Different system"},
		{"role": "user", "content": "First question"},
	}}
	if conversationID(turnDiffSys, req, "claude-opus-5-5") == id1 {
		t.Fatal("different system prompt produced same conversation_id")
	}
	noUser := chatRequest{Messages: []map[string]any{{"role": "system", "content": "only system"}}}
	if conversationID(noUser, req, "claude-opus-5-5") == conversationID(noUser, req, "claude-opus-5-5") {
		t.Fatal("no-user fallback did not generate random ID")
	}
}

func TestSameFrameTurnEndedAndToolBatch(t *testing.T) {
	state := runState{tools: []chatTool{{Name: "read", Schema: map[string]any{}}}, seen: map[string]string{}, estimate: 10}
	// Put TurnEnded (field 1 -> update 14) BEFORE tool call (field 2) and tool batch (field 1 -> update 27) in ONE Connect frame.
	argument := bytes.Join([][]byte{
		wireBytes(1, []byte("magpie-read")),
		wireBytes(2, append(wireBytes(1, []byte("path")), wireBytes(2, wireBytes(3, []byte("a.txt")))...)),
		wireBytes(3, []byte("call_same_frame")),
		wireBytes(4, []byte("magpie")),
		wireBytes(5, []byte("read")),
		wireBytes(9, []byte("magpie")),
	}, nil)
	exec := append(append(testUint(1, 7), wireBytes(15, []byte("exec-7"))...), wireBytes(11, argument)...)
	combinedPayload := bytes.Join([][]byte{
		wireBytes(1, wireBytes(14, []byte{8, 100, 16, 25, 24, 80})),
		wireBytes(2, exec),
		wireBytes(1, wireBytes(27, testUint(1, 1))),
	}, nil)
	var events []runEvent
	err := state.decode(bytes.NewReader(wireFrame(combinedPayload, 0)), func([]byte) error { return nil }, func(ev runEvent) bool {
		events = append(events, ev)
		return true
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(events) != 2 || events[0].tool == nil || events[1].stop != "tool_calls" {
		t.Fatalf("same-frame TurnEnded truncated tool call: %+v", events)
	}
	if events[1].usage["prompt_tokens"] != uint64(100) || events[1].usage["completion_tokens"] != uint64(25) {
		t.Fatalf("lost usage from same-frame TurnEnded: %+v", events[1].usage)
	}
}

func TestH2BidiStreamingPrefetchReuseAndImmediateTeardown(t *testing.T) {
	var sawProto atomic.Int32
	var sawPrefetched atomic.Int32
	var runCount atomic.Int32
	var mu sync.Mutex
	var lastGetBlobCount int

	srv, conns := newH2TestServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "GetServerConfig") {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{}`))
			return
		}
		if !strings.HasSuffix(r.URL.Path, "/agent.v1.AgentService/Run") {
			http.NotFound(w, r)
			return
		}
		sawProto.Store(int32(r.ProtoMajor))
		n := runCount.Add(1)
		w.Header().Set("Content-Type", "application/connect+proto")
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)

		// Read Frame 0 (AgentRunRequest)
		frame0, _, err := readConnectFrame(r.Body)
		if err != nil {
			return
		}
		outer, err := pbFields(frame0)
		if err != nil {
			return
		}
		runFields, err := pbFields(pbGet(outer, 1).data)
		if err != nil {
			return
		}
		prefetched := 0
		for _, f := range runFields {
			if f.number == 17 {
				prefetched++
			}
		}
		sawPrefetched.Store(int32(prefetched))

		// On run #2, test fallback get_blob_args over the live H2 bidi stream!
		getBlobs := 0
		if n == 2 {
			stateBytes := pbGet(runFields, 1).data
			stateFields, _ := pbFields(stateBytes)
			for _, sf := range stateFields {
				if sf.number == 1 {
					ask := append(testUint(1, 55), wireBytes(2, wireBytes(1, sf.data))...)
					_, _ = w.Write(wireFrame(wireBytes(4, ask), 0))
					flusher.Flush()
					replyFrame, _, rerr := readConnectFrame(r.Body)
					if rerr != nil {
						return
					}
					if pbGet(mustFields(t, replyFrame), 3) != nil {
						getBlobs++
					}
					break
				}
			}
		}
		mu.Lock()
		lastGetBlobCount = getBlobs
		mu.Unlock()

		// Send text delta
		_, _ = w.Write(wireFrame(wireBytes(1, wireBytes(1, wireBytes(1, []byte("h2-fast-reply")))), 0))
		flusher.Flush()
		// Send 3 trailing set_blob_args, then TurnEnded, then intentionally hold the HTTP/2 stream open for 3s!
		for i := uint64(1); i <= 3; i++ {
			setArgs := append(testUint(1, 100+i), wireBytes(3, append(wireBytes(1, []byte("id")), wireBytes(2, []byte("val"))...))...)
			_, _ = w.Write(wireFrame(wireBytes(4, setArgs), 0))
		}
		_, _ = w.Write(wireFrame(wireBytes(1, wireBytes(14, []byte{8, 50, 16, 12, 24, 40})), 0))
		flusher.Flush()

		// Sleep until client cancels stream (verifies immediate teardown without waiting 3s!)
		select {
		case <-r.Context().Done():
		case <-time.After(3 * time.Second):
		}
	}))

	p := newTestRuntime(t)
	attachTestServer(p, srv)
	// Pre-warm endpoint cache to mirror prod (where GetServerConfig targets api2.cursor.sh
	// while Run targets agentn.global.api5.cursor.sh).
	p.agentEndpoints[digest("synthetic-host-token")] = agentEndpointCache{url: srv.URL, at: time.Now(), listed: true}
	host := newSyntheticHost(t, "h2-ctx")

	for i := 1; i <= 3; i++ {
		start := time.Now()
		streamID := fmt.Sprintf("stream-%d", i)
		host.mu.Lock()
		host.chunks = nil
		host.closed = make(chan struct{})
		host.mu.Unlock()

		payload := base64.StdEncoding.EncodeToString([]byte(`{"model":"fixture-model","messages":[{"role":"user","content":"hello"}]}`))
		req, _ := json.Marshal(map[string]any{
			"host_callback_id": host.context,
			"StorageJSON":      syntheticCredentials(),
			"Format":           "openai",
			"Model":            "cursor/fixture-model",
			"Payload":          payload,
			"stream_id":        streamID,
		})
		raw := dispatch(p, "executor.execute_stream", req, host.call)
		if !strings.Contains(string(raw), `"ok":true`) {
			t.Fatalf("run %d failed: %s", i, raw)
		}
		if !strings.Contains(string(raw), "transport=h2-bidi") {
			t.Fatalf("expected h2-bidi continuity header, got: %s", raw)
		}
		select {
		case <-host.closed:
		case <-time.After(1 * time.Second):
			t.Fatalf("run %d hung waiting for stream close (post-token hang regression)", i)
		}
		if elapsed := time.Since(start); elapsed > 800*time.Millisecond {
			t.Fatalf("run %d took %v (blocked on server sleep after TurnEnded)", i, elapsed)
		}
		host.mu.Lock()
		out := string(host.chunks)
		host.mu.Unlock()
		if !strings.Contains(out, "h2-fast-reply") || !strings.Contains(out, "[DONE]") {
			t.Fatalf("run %d missing output or [DONE]: %s", i, out)
		}
	}

	if sawProto.Load() != 2 {
		t.Fatalf("expected HTTP/2 (ProtoMajor=2), got %d", sawProto.Load())
	}
	if sawPrefetched.Load() == 0 {
		t.Fatal("expected pre_fetched_blobs (field 17) on H2 Run")
	}
	mu.Lock()
	gotBlobs := lastGetBlobCount
	mu.Unlock()
	if gotBlobs != 0 {
		// run #3 had 0 get_blob_args, run #2 exercised get_blob_args
		t.Fatalf("expected run #3 to use 0 get_blob_args, got %d", gotBlobs)
	}
	if gotConns := conns.Load(); gotConns != 1 {
		t.Fatalf("expected persistent H2 connection reuse (1 TCP conn across 3 runs + config), got %d", gotConns)
	}
}

func TestH2BlockedFallsBackToPooledH1(t *testing.T) {
	var h2Attempts atomic.Int32
	var h1Runs atomic.Int32
	var mu sync.Mutex
	readyCh := map[string]chan struct{}{}

	srv, conns := newH2TestServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "GetServerConfig"):
			_, _ = w.Write([]byte(`{}`))
		case strings.HasSuffix(r.URL.Path, "/agent.v1.AgentService/Run"):
			h2Attempts.Add(1)
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		case strings.HasSuffix(r.URL.Path, "/agent.v1.AgentService/RunSSE"):
			h1Runs.Add(1)
			id := r.Header.Get("X-Request-Id")
			mu.Lock()
			ch := readyCh[id]
			if ch == nil {
				ch = make(chan struct{})
				readyCh[id] = ch
			}
			mu.Unlock()
			select {
			case <-ch:
			case <-r.Context().Done():
				return
			}
			w.Header().Set("Content-Type", "application/connect+proto")
			_, _ = w.Write(syntheticReply())
		case strings.HasSuffix(r.URL.Path, "/aiserver.v1.BidiService/BidiAppend"):
			id := r.Header.Get("X-Request-Id")
			mu.Lock()
			ch := readyCh[id]
			if ch == nil {
				ch = make(chan struct{})
				readyCh[id] = ch
			}
			mu.Unlock()
			select {
			case <-ch:
			default:
				close(ch)
			}
			_, _ = w.Write([]byte(`{}`))
		default:
			http.NotFound(w, r)
		}
	}))

	p := newTestRuntime(t)
	attachTestServer(p, srv)
	host := newSyntheticHost(t, "fallback-ctx")

	for i := 0; i < 2; i++ {
		payload := base64.StdEncoding.EncodeToString([]byte(`{"model":"fixture-model","messages":[{"role":"user","content":"hi"}]}`))
		req, _ := json.Marshal(map[string]any{
			"host_callback_id": host.context,
			"StorageJSON":      syntheticCredentials(),
			"Format":           "openai",
			"Model":            "cursor/fixture-model",
			"Payload":          payload,
		})
		raw := dispatch(p, "executor.execute", req, host.call)
		if !strings.Contains(string(raw), `"ok":true`) {
			t.Fatalf("attempt %d failed: %s", i, raw)
		}
	}
	if h2Attempts.Load() != 1 {
		t.Fatalf("expected H2 cooldown to skip H2 on second attempt, got %d attempts", h2Attempts.Load())
	}
	if h1Runs.Load() != 2 {
		t.Fatalf("expected 2 pooled H1 fallback runs, got %d", h1Runs.Load())
	}
	if conns.Load() > 2 {
		t.Fatalf("expected pooled connections on H1 fallback, got %d", conns.Load())
	}
}

func TestRegionalErrorRediscoversAgentURL(t *testing.T) {
	var primaryHits atomic.Int32
	var discoveredHits atomic.Int32

	discoveredSrv, _ := newH2TestServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/agent.v1.AgentService/Run") {
			discoveredHits.Add(1)
			_, _, _ = readConnectFrame(r.Body)
			w.Header().Set("Content-Type", "application/connect+proto")
			_, _ = w.Write(syntheticReply())
			return
		}
		http.NotFound(w, r)
	}))

	primarySrv, _ := newH2TestServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "GetServerConfig"):
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprintf(w, `{"agentUrlConfig":{"agentUrl":%q}}`, discoveredSrv.URL)
		case strings.HasSuffix(r.URL.Path, "/agent.v1.AgentService/Run"):
			primaryHits.Add(1)
			w.WriteHeader(http.StatusForbidden)
			_, _ = w.Write([]byte(`{"code":"permission_denied","message":"model unavailable in this region"}`))
		default:
			http.NotFound(w, r)
		}
	}))

	p := newTestRuntime(t)
	p.apiBase = primarySrv.URL
	p.agentDefaultHost = primarySrv.URL
	// Client trusts both self-signed test servers' certs by dispatching to matching server transport.
	p.clientFactory = func(_ string) *http.Client {
		tr := primarySrv.Client().Transport.(*http.Transport).Clone()
		tr.TLSClientConfig.InsecureSkipVerify = true
		return &http.Client{Transport: tr}
	}
	host := newSyntheticHost(t, "region-ctx")
	payload := base64.StdEncoding.EncodeToString([]byte(`{"model":"fixture-model","messages":[{"role":"user","content":"hi"}]}`))
	req, _ := json.Marshal(map[string]any{
		"host_callback_id": host.context,
		"StorageJSON":      syntheticCredentials(),
		"Format":           "openai",
		"Model":            "cursor/fixture-model",
		"Payload":          payload,
	})
	raw := dispatch(p, "executor.execute", req, host.call)
	if !strings.Contains(string(raw), `"ok":true`) {
		t.Fatalf("regional retry failed: %s", raw)
	}
	if primaryHits.Load() != 1 || discoveredHits.Load() != 1 {
		t.Fatalf("expected 1 primary hit and 1 discovered hit, got %d / %d", primaryHits.Load(), discoveredHits.Load())
	}
}

func TestProxyResolutionPrecedence(t *testing.T) {
	p := newTestRuntime(t)
	if got := parseProxyFromConfigYAML([]byte("# comment\nproxy-url: \"http://cfg:8080\" # inline\n")); got != "http://cfg:8080" {
		t.Fatalf("unexpected yaml proxy: %q", got)
	}
	p.setHostProxy("http://host:8080")
	if got := p.resolveProxy(rpcRequest{}, nil); got != "http://host:8080" {
		t.Fatalf("expected cached host proxy, got %q", got)
	}
	p.setConfigProxy("http://cfg:8080")
	if got := p.resolveProxy(rpcRequest{}, nil); got != "http://cfg:8080" {
		t.Fatalf("expected config proxy over host proxy, got %q", got)
	}
	if got := p.resolveProxy(rpcRequest{}, map[string]any{"proxy_url": "http://acct:8080"}); got != "http://acct:8080" {
		t.Fatalf("expected account proxy over config proxy, got %q", got)
	}
}

func mustFields(t *testing.T, data []byte) []pbField {
	t.Helper()
	fs, err := pbFields(data)
	if err != nil {
		t.Fatal(err)
	}
	return fs
}
