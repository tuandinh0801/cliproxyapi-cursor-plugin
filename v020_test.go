package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestConnectFrameGzipThresholdAndRoundTrip(t *testing.T) {
	// Small payload (< 1024B) stays uncompressed (flags=0x00).
	small := []byte("short frame payload")
	fSmall := connectFrameGzip(small)
	if fSmall[0] != 0 {
		t.Fatalf("expected uncompressed flag 0x00 for small frame, got 0x%02x", fSmall[0])
	}
	got, end, err := readConnectFrame(bytes.NewReader(fSmall))
	if err != nil || end || !bytes.Equal(got, small) {
		t.Fatalf("small round-trip failed: err=%v end=%v got=%q", err, end, got)
	}

	// Large compressible payload (>= 1024B) compresses with flags=0x01 and shrinks significantly.
	large := bytes.Repeat([]byte(`{"role":"user","content":"repetitive json blob for gzip compression test"}`), 40)
	fLarge := connectFrameGzip(large)
	if fLarge[0] != 1 {
		t.Fatalf("expected gzip flag 0x01 for large compressible frame, got 0x%02x", fLarge[0])
	}
	if len(fLarge) >= len(large)/3 {
		t.Fatalf("expected strong gzip shrink, raw=%d framed=%d", len(large), len(fLarge))
	}
	gotLarge, endLarge, errLarge := readConnectFrame(bytes.NewReader(fLarge))
	if errLarge != nil || endLarge || !bytes.Equal(gotLarge, large) {
		t.Fatalf("large gzip round-trip failed: err=%v end=%v len=%d", errLarge, endLarge, len(gotLarge))
	}

	// Incompressible random payload (>= 1024B) falls back to flags=0x00.
	incomp := make([]byte, 2048)
	_, _ = rand.Read(incomp)
	fIncomp := connectFrameGzip(incomp)
	if fIncomp[0] != 0 {
		t.Fatalf("expected uncompressed fallback 0x00 for incompressible data, got 0x%02x", fIncomp[0])
	}
}

func TestEdgeRoutingPrefersAgentnURLAndSWRNoStall(t *testing.T) {
	var configHits atomic.Int32
	configEntered := make(chan struct{}, 4)
	configRelease := make(chan struct{})

	srv, _ := newH2TestServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "GetServerConfig") {
			configHits.Add(1)
			select {
			case configEntered <- struct{}{}:
			default:
			}
			<-configRelease
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"agentUrlConfig":{"agentUrl":"https://agent.legacy.cursor.sh","agentnUrl":"https://agentn.us.api5.cursor.sh"}}`))
			return
		}
		http.NotFound(w, r)
	}))

	p := newTestRuntime(t)
	attachTestServer(p, srv)
	token := "swr-token"
	key := digest(token)

	// 1. Fresh discovery prefers agentnUrl over agentUrl.
	close(configRelease)
	got := p.discoverAgentBaseURL(context.Background(), token, "")
	if got != "https://agentn.us.api5.cursor.sh" {
		t.Fatalf("expected agentnUrl preferred over agentUrl, got %q", got)
	}

	// 2. Expire cache beyond 10m TTL and verify SWR returns cached URL immediately without blocking!
	configRelease = make(chan struct{})
	p.transportMu.Lock()
	p.agentEndpoints[key] = agentEndpointCache{
		url:    "https://agentn.us.api5.cursor.sh",
		at:     time.Now().Add(-15 * time.Minute),
		listed: true,
	}
	p.transportMu.Unlock()

	start := time.Now()
	staleURL := p.agentBaseURL(context.Background(), token, "", false)
	if elapsed := time.Since(start); elapsed > 100*time.Millisecond {
		t.Fatalf("SWR blocked on expired GetServerConfig for %v", elapsed)
	}
	if staleURL != "https://agentn.us.api5.cursor.sh" {
		t.Fatalf("expected cached stale URL, got %q", staleURL)
	}
	// Background refresh should have started.
	select {
	case <-configEntered:
	case <-time.After(2 * time.Second):
		t.Fatal("SWR did not trigger background GetServerConfig refresh")
	}
	close(configRelease)

	// 3. Working global edge is preserved when not regionally rejected.
	p.markAgentGlobalOK(token, p.defaultAgentURL())
	kept := p.discoverAgentBaseURL(context.Background(), token, "")
	if kept != p.defaultAgentURL() {
		t.Fatalf("expected working global edge %q to be preserved, got %q", p.defaultAgentURL(), kept)
	}
	// Once regionally rejected, discovery switches to agentnUrl.
	p.markAgentRegionalRejected(token, p.defaultAgentURL())
	switched := p.discoverAgentBaseURL(context.Background(), token, "")
	if switched != "https://agentn.us.api5.cursor.sh" {
		t.Fatalf("expected regional rejection to switch to agentnUrl, got %q", switched)
	}
}

func TestCatalogSWRNoStall(t *testing.T) {
	var hits atomic.Int32
	started := make(chan struct{}, 2)
	release := make(chan struct{})

	srv, _ := newH2TestServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if strings.HasSuffix(r.URL.Path, "AvailableModels") {
			hits.Add(1)
			select {
			case started <- struct{}{}:
			default:
			}
			<-release
			_, _ = w.Write([]byte(`{"models":[{"name":"claude-opus-5-5","contextTokenLimit":300000}]}`))
			return
		}
		_, _ = w.Write([]byte(`{"models":[]}`))
	}))

	p := newTestRuntime(t)
	attachTestServer(p, srv)
	token := "catalog-swr-token"
	key := digest(token)
	p.mu.Lock()
	p.models[key] = modelCache{
		At:      time.Now().Add(-20 * time.Minute),
		Entries: []modelEntry{{ID: "old-model", Run: "old-model"}},
	}
	p.mu.Unlock()

	s := p.newScope(nil, "")
	defer s.close()
	start := time.Now()
	entries, err := p.catalogWithProxy(s, token, "")
	if err != nil {
		t.Fatal(err)
	}
	if elapsed := time.Since(start); elapsed > 100*time.Millisecond {
		t.Fatalf("catalog SWR stalled for %v", elapsed)
	}
	if len(entries) != 1 || entries[0].ID != "old-model" {
		t.Fatalf("expected stale cached entries immediately, got %+v", entries)
	}
	select {
	case <-started:
	case <-time.After(2 * time.Second):
		t.Fatal("catalog SWR did not trigger background refresh")
	}
	close(release)
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		p.mu.Lock()
		cur := p.models[key].Entries
		p.mu.Unlock()
		if len(cur) == 1 && cur[0].ID == "claude-opus-5-5" {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("background catalog refresh did not update cache")
}

func TestModelCallCompletedEarlyFinishAndTailDrain(t *testing.T) {
	tailAcked := make(chan struct{}, 1)
	srv, _ := newH2TestServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "GetServerConfig") {
			_, _ = w.Write([]byte(`{}`))
			return
		}
		if !strings.HasSuffix(r.URL.Path, "/agent.v1.AgentService/Run") {
			http.NotFound(w, r)
			return
		}
		if r.Header.Get("Connect-Content-Encoding") != "gzip" || r.Header.Get("Connect-Accept-Encoding") != "gzip" {
			t.Errorf("missing Connect gzip headers: %v", r.Header)
		}
		_, _, err := readConnectFrame(r.Body)
		if err != nil {
			return
		}
		w.Header().Set("Content-Type", "application/connect+proto")
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)

		// Emit text delta
		_, _ = w.Write(wireFrame(wireBytes(1, wireBytes(1, wireBytes(1, []byte("fast-answer")))), 0))
		// Emit ModelCallCompletedUpdate (f31: f2=1500, f3=42, f4=1200, f5=200, f6=10)
		f31 := protobuf(nil).text(1, "call-1").uint(2, 1500).uint(3, 42).uint(4, 1200).uint(5, 200).uint(6, 10)
		_, _ = w.Write(wireFrame(wireBytes(1, wireBytes(31, f31)), 0))
		flusher.Flush()

		// Delay 400ms before sending trailing KV_SET_BLOB + final Checkpoint + TurnEnded!
		// Caller MUST finish well before this 400ms delay!
		time.Sleep(400 * time.Millisecond)
		setArgs := append(testUint(1, 77), wireBytes(3, append(wireBytes(1, bytes.Repeat([]byte{0xab}, 32)), wireBytes(2, []byte(`{"role":"assistant","content":"fast-answer"}`))...))...)
		_, _ = w.Write(wireFrame(wireBytes(4, setArgs), 0))
		flusher.Flush()

		// Wait for detached tail drain to ACK KV_SET_BLOB!
		ackFrame, _, err := readConnectFrame(r.Body)
		if err == nil && pbGet(mustFields(t, ackFrame), 3) != nil {
			cp := protobuf(nil).bytes(1, bytes.Repeat([]byte{0x11}, 32)).uint(10, 1)
			_, _ = w.Write(wireFrame(wireBytes(3, cp), 0))
			_, _ = w.Write(wireFrame(wireBytes(1, wireBytes(14, protobuf(nil).uint(1, 1500).uint(2, 42).uint(3, 1200).uint(4, 200))), 0))
			_, _ = w.Write(wireFrame([]byte(`{}`), 2))
			flusher.Flush()
			select {
			case tailAcked <- struct{}{}:
			default:
			}
		}
	}))

	p := newTestRuntime(t)
	attachTestServer(p, srv)
	p.agentEndpoints[digest("synthetic-host-token")] = agentEndpointCache{url: srv.URL, at: time.Now(), listed: true}
	host := newSyntheticHost(t, "early-f31-ctx")

	start := time.Now()
	payload := base64.StdEncoding.EncodeToString([]byte(`{"model":"fixture-model","messages":[{"role":"user","content":"hi"}]}`))
	req, _ := json.Marshal(map[string]any{
		"host_callback_id": host.context,
		"StorageJSON":      syntheticCredentials(),
		"Format":           "openai",
		"Model":            "cursor/fixture-model",
		"AuthID":           "acct-1",
		"Payload":          payload,
		"stream_id":        "s-f31",
	})
	raw := dispatch(p, "executor.execute_stream", req, host.call)
	if !strings.Contains(string(raw), `"ok":true`) {
		t.Fatalf("execute_stream failed: %s", raw)
	}
	select {
	case <-host.closed:
	case <-time.After(300 * time.Millisecond):
		t.Fatalf("stream did not finish early on ModelCallCompletedUpdate (waited for delayed TurnEnded!)")
	}
	elapsed := time.Since(start)
	if elapsed >= 350*time.Millisecond {
		t.Fatalf("expected early finish well under 350ms, took %v", elapsed)
	}
	host.mu.Lock()
	chunks := string(host.chunks)
	host.mu.Unlock()
	if !strings.Contains(chunks, "fast-answer") || !strings.Contains(chunks, `"prompt_tokens":1500`) || !strings.Contains(chunks, `"cached_tokens":1200`) || !strings.Contains(chunks, "[DONE]") {
		t.Fatalf("missing expected content/f31 usage/[DONE]: %s", chunks)
	}

	// Verify background tail drain ACKed KV_SET_BLOB and saved the checkpoint!
	select {
	case <-tailAcked:
	case <-time.After(2 * time.Second):
		t.Fatal("detached tail drain did not ACK trailing KV_SET_BLOB")
	}
	deadline := time.Now().Add(1 * time.Second)
	for time.Now().Before(deadline) {
		if p.checkpoints.len() == 1 {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("detached tail drain did not persist ConversationCheckpointUpdate")
}

func TestInternalExecF31DoesNotEarlyFinishBeforeCallerTool(t *testing.T) {
	// Reproduces live Probe B: text preamble -> TOOL_BATCH(1) + EXEC(36) -> f31 -> TOOL_BATCH(1) + EXEC(11) -> f31.
	state := &runState{tools: []chatTool{{Name: "read", Schema: map[string]any{}}}, seen: map[string]string{}, estimate: 10}
	var events []runEvent
	emit := func(ev runEvent) bool { events = append(events, ev); return true }
	send := func([]byte) error { return nil }

	// Frame 1: text preamble
	out, err := state.applyFrame(connectFrameMsg{data: wireBytes(1, wireBytes(1, wireBytes(1, []byte("Checking now."))))}, send, emit, true)
	if err != nil || out != stepContinue {
		t.Fatalf("frame 1: out=%v err=%v", out, err)
	}
	// Frame 2: TOOL_BATCH(1) + EXEC(36) McpState
	exec36 := append(append(testUint(1, 0), wireBytes(15, []byte("e0"))...), wireBytes(36, nil)...)
	f2 := append(wireBytes(1, wireBytes(27, testUint(1, 1))), wireBytes(2, exec36)...)
	out, err = state.applyFrame(connectFrameMsg{data: f2}, send, emit, true)
	if err != nil || out != stepContinue {
		t.Fatalf("frame 2 (internal exec 36): expected stepContinue, got out=%v err=%v", out, err)
	}
	// Frame 3: f31 for internal exec(36) step MUST NOT early-finish!
	f31 := protobuf(nil).text(1, "c1").uint(2, 500).uint(3, 20)
	out, err = state.applyFrame(connectFrameMsg{data: wireBytes(1, wireBytes(31, f31))}, send, emit, true)
	if err != nil || out != stepContinue {
		t.Fatalf("frame 3 (f31 after internal exec): MUST NOT early finish, got out=%v err=%v", out, err)
	}
	// Frame 4: caller tool call EXEC(11) + TOOL_BATCH(1)
	arg := bytes.Join([][]byte{
		wireBytes(1, []byte("magpie-read")),
		wireBytes(2, append(wireBytes(1, []byte("path")), wireBytes(2, wireBytes(3, []byte("x.go")))...)),
		wireBytes(3, []byte("toolu_step1")),
		wireBytes(4, []byte("magpie")),
		wireBytes(5, []byte("read")),
		wireBytes(9, []byte("magpie")),
	}, nil)
	exec11 := append(append(testUint(1, 1), wireBytes(15, []byte("e1"))...), wireBytes(11, arg)...)
	f4 := append(wireBytes(1, wireBytes(27, testUint(1, 1))), wireBytes(2, exec11)...)
	out, err = state.applyFrame(connectFrameMsg{data: f4}, send, emit, true)
	if err != nil || out != stepToolsReady {
		t.Fatalf("frame 4 (caller tool): expected stepToolsReady, got out=%v err=%v", out, err)
	}
	if state.calls != 1 || len(state.pendingExecs) != 1 || state.pendingExecs[0].CallID != "toolu_step1" {
		t.Fatalf("unexpected pendingExecs: %+v", state.pendingExecs)
	}
}

func TestParkedH2ToolContinuationAndFallback(t *testing.T) {
	var runRequests atomic.Int32
	var getBlobRequests atomic.Int32
	var receivedResults []string
	var mu sync.Mutex

	srv, _ := newH2TestServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "GetServerConfig") {
			_, _ = w.Write([]byte(`{}`))
			return
		}
		if !strings.HasSuffix(r.URL.Path, "/agent.v1.AgentService/Run") {
			http.NotFound(w, r)
			return
		}
		runNum := runRequests.Add(1)
		w.Header().Set("Content-Type", "application/connect+proto")
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)

		// Frame 0: AgentRunRequest
		f0, _, err := readConnectFrame(r.Body)
		if err != nil {
			return
		}
		outer := mustFields(t, f0)
		runFs := mustFields(t, pbGet(outer, 1).data)
		stateFs := mustFields(t, pbGet(runFs, 1).data)
		// Request 1 blob on initial Run to confirm KV_GET_BLOB happens ONLY on initial Run!
		for _, sf := range stateFs {
			if sf.number == 1 {
				getBlobRequests.Add(1)
				ask := append(testUint(1, 10), wireBytes(2, wireBytes(1, sf.data))...)
				_, _ = w.Write(wireFrame(wireBytes(4, ask), 0))
				flusher.Flush()
				_, _, _ = readConnectFrame(r.Body)
				break
			}
		}

		if runNum == 2 {
			// Fallback fresh run: just return final text
			_, _ = w.Write(wireFrame(wireBytes(1, wireBytes(1, wireBytes(1, []byte("fresh-fallback-ok")))), 0))
			_, _ = w.Write(wireFrame(wireBytes(1, wireBytes(14, protobuf(nil).uint(1, 100).uint(2, 10))), 0))
			_, _ = w.Write(wireFrame([]byte(`{}`), 2))
			flusher.Flush()
			return
		}

		// Step 1: emit tool_call toolu_1 (Cursor holds Step 1's f31 until AFTER
		// client sends tool_result on Step 2 — mirror real Cursor wire timing!)
		emitTool := func(id uint64, execID, callID, name, argVal string) {
			arg := bytes.Join([][]byte{
				wireBytes(1, []byte("magpie-"+name)),
				wireBytes(2, append(wireBytes(1, []byte("k")), wireBytes(2, wireBytes(3, []byte(argVal)))...)),
				wireBytes(3, []byte(callID)),
				wireBytes(4, []byte("magpie")),
				wireBytes(5, []byte(name)),
				wireBytes(9, []byte("magpie")),
			}, nil)
			exec := append(append(testUint(1, id), wireBytes(15, []byte(execID))...), wireBytes(11, arg)...)
			_, _ = w.Write(wireFrame(append(wireBytes(1, wireBytes(27, testUint(1, 1))), wireBytes(2, exec)...), 0))
			flusher.Flush()
		}
		emitTool(1, "exec-1", "toolu_1", "lookup", "a")

		// Wait for resumed tool result #1 (ExecClientMessage f2 + stream_close f5)
		readToolResult := func() string {
			for {
				frame, _, rerr := readConnectFrame(r.Body)
				if rerr != nil {
					return ""
				}
				fs := mustFields(t, frame)
				if ecm := pbGet(fs, 2); ecm != nil {
					efs := mustFields(t, ecm.data)
					mcpRes := mustFields(t, pbGet(efs, 11).data)
					succ := mustFields(t, pbGet(mcpRes, 1).data)
					item := mustFields(t, pbGet(succ, 1).data)
					txt := pbText(mustFields(t, pbGet(item, 1).data), 1)
					// Also consume stream_close
					_, _, _ = readConnectFrame(r.Body)
					return txt
				}
			}
		}
		r1 := readToolResult()
		mu.Lock()
		receivedResults = append(receivedResults, r1)
		mu.Unlock()

		// Cursor emits Step 1's f31 right after receiving tool result #1, then emits tool_call toolu_2!
		f31Step1 := protobuf(nil).text(1, "mc1").uint(2, 1200).uint(3, 55).uint(4, 1000).uint(5, 100)
		_, _ = w.Write(wireFrame(wireBytes(1, wireBytes(31, f31Step1)), 0))
		flusher.Flush()
		emitTool(2, "exec-2", "toolu_2", "lookup", "b")

		r2 := readToolResult()
		mu.Lock()
		receivedResults = append(receivedResults, r2)
		mu.Unlock()

		// Cursor emits Step 2's f31 right after tool result #2, then streams Step 3 final text + Step 3's f31 + TurnEnded!
		f31Step2 := protobuf(nil).text(1, "mc2").uint(2, 1400).uint(3, 60).uint(4, 1250).uint(5, 80)
		_, _ = w.Write(wireFrame(wireBytes(1, wireBytes(31, f31Step2)), 0))
		_, _ = w.Write(wireFrame(wireBytes(1, wireBytes(1, wireBytes(1, []byte("done:"+r1+"+"+r2)))), 0))
		f31Step3 := protobuf(nil).text(1, "mc3").uint(2, 1600).uint(3, 25).uint(4, 1500).uint(5, 50)
		_, _ = w.Write(wireFrame(wireBytes(1, wireBytes(31, f31Step3)), 0))
		_, _ = w.Write(wireFrame(wireBytes(1, wireBytes(14, protobuf(nil).uint(1, 1600).uint(2, 25).uint(3, 1500).uint(4, 50))), 0))
		_, _ = w.Write(wireFrame([]byte(`{}`), 2))
		flusher.Flush()
	}))

	p := newTestRuntime(t)
	attachTestServer(p, srv)
	p.agentEndpoints[digest("synthetic-host-token")] = agentEndpointCache{url: srv.URL, at: time.Now(), listed: true}
	host := newSyntheticHost(t, "parked-ctx")

	callClaude := func(messages []any) (map[string]any, string) {
		body := map[string]any{
			"model":      "cursor/fixture-model",
			"max_tokens": 512,
			"thinking":   map[string]any{"type": "adaptive"},
			"metadata":   map[string]any{"user_id": "user_1_account__session_parktest"},
			"tools": []any{map[string]any{
				"name":         "lookup",
				"description":  "lookup key",
				"input_schema": map[string]any{"type": "object", "properties": map[string]any{"k": map[string]any{"type": "string"}}},
			}},
			"messages": messages,
		}
		req, _ := json.Marshal(map[string]any{
			"host_callback_id": host.context,
			"StorageJSON":      syntheticCredentials(),
			"Format":           "claude",
			"Model":            "cursor/fixture-model",
			"AuthID":           "acct-park",
			"Payload":          base64.StdEncoding.EncodeToString(encodeJSON(body)),
		})
		raw := dispatch(p, "executor.execute", req, host.call)
		var env struct {
			OK     bool `json:"ok"`
			Result struct {
				Payload []byte
				Headers http.Header
			}
		}
		if err := json.Unmarshal(raw, &env); err != nil || !env.OK {
			t.Fatalf("claude execute failed: %s", raw)
		}
		obj, err := jsonObject(env.Result.Payload)
		if err != nil {
			t.Fatal(err)
		}
		return obj, env.Result.Headers.Get("X-Cursor-Continuity")
	}

	// Step 1 — must finish immediately on tool_use without any 600ms f31 stall!
	m1 := []any{map[string]any{"role": "user", "content": "run lookup"}}
	t1Start := time.Now()
	res1, hdr1 := callClaude(m1)
	if elapsed := time.Since(t1Start); elapsed > 200*time.Millisecond {
		t.Fatalf("step 1 tool turn stalled for %v (f31ToolWait regression)", elapsed)
	}
	if str(res1["stop_reason"]) != "tool_use" {
		t.Fatalf("step 1 expected tool_use: %v", res1)
	}
	_ = hdr1

	// Step 2 (resumes parked H2!) — captures Step 1's real f31 usage arriving after tool_result #1 with zero stall!
	m2 := append(m1,
		map[string]any{"role": "assistant", "content": res1["content"]},
		map[string]any{"role": "user", "content": []any{map[string]any{"type": "tool_result", "tool_use_id": "toolu_1", "content": "val-A"}}},
	)
	t2Start := time.Now()
	res2, hdr2 := callClaude(m2)
	if elapsed := time.Since(t2Start); elapsed > 200*time.Millisecond {
		t.Fatalf("step 2 tool turn stalled for %v (f31ToolWait regression)", elapsed)
	}
	if !strings.Contains(hdr2, "parked-h2") {
		t.Fatalf("step 2 expected parked-h2 continuity header, got %q", hdr2)
	}
	if str(res2["stop_reason"]) != "tool_use" {
		t.Fatalf("step 2 expected tool_use: %v", res2)
	}
	u2 := object(res2["usage"])
	if uint64Of(u2["cache_read_input_tokens"]) != 1000 || uint64Of(u2["input_tokens"]) != 100 || uint64Of(u2["output_tokens"]) != 55 {
		t.Fatalf("step 2 did not capture real f31 usage: %v", u2)
	}

	// Step 3 (resumes SAME parked H2!) — Step 3's own f31 overwrites Step 2's pre-output f31!
	m3 := append(m2,
		map[string]any{"role": "assistant", "content": res2["content"]},
		map[string]any{"role": "user", "content": []any{map[string]any{"type": "tool_result", "tool_use_id": "toolu_2", "content": "val-B"}}},
	)
	res3, hdr3 := callClaude(m3)
	if !strings.Contains(hdr3, "parked-h2") {
		t.Fatalf("step 3 expected parked-h2 continuity header, got %q", hdr3)
	}
	if str(res3["stop_reason"]) != "end_turn" {
		t.Fatalf("step 3 expected end_turn: %v", res3)
	}
	u3 := object(res3["usage"])
	if uint64Of(u3["cache_read_input_tokens"]) != 1500 || uint64Of(u3["output_tokens"]) != 25 {
		t.Fatalf("step 3 did not get step 3's own real f31 usage: %v", u3)
	}
	blocks := array(res3["content"])
	if len(blocks) != 1 || str(object(blocks[0])["text"]) != "done:val-A+val-B" {
		t.Fatalf("step 3 unexpected content: %v", res3["content"])
	}
	if runRequests.Load() != 1 {
		t.Fatalf("expected 1 single H2 /Run across all 3 steps, got %d", runRequests.Load())
	}
	if getBlobRequests.Load() != 1 {
		t.Fatalf("expected 1 KV_GET_BLOB (Step 1 only; 0 on Steps 2 & 3), got %d", getBlobRequests.Load())
	}

	// Test parked fallback when a parked session dies before first output!
	deadSess := &parkedSession{
		key:         parkedSessionKey("acct-park", "fixture-model", []string{"toolu_dead"}),
		authID:      "acct-park",
		tokenDigest: digest("synthetic-host-token"),
		modelID:     "fixture-model",
		toolsDigest: toolsDigest([]chatTool{{Name: "lookup", Description: "lookup key", SchemaText: `{"properties":{"k":{"type":"string"}},"type":"object"}`}}),
		resumeCh:    make(chan *sessionResume, 1),
		cancel:      func() {},
	}
	// Precompute baseDigest for fallback test
	mDeadPrefix := []any{map[string]any{"role": "user", "content": "dead test"}}
	pChat, pTools, _ := parseClaudeRequest(encodeJSON(map[string]any{
		"model":    "cursor/fixture-model",
		"tools":    []any{map[string]any{"name": "lookup", "description": "lookup key", "input_schema": map[string]any{"type": "object", "properties": map[string]any{"k": map[string]any{"type": "string"}}}}},
		"messages": mDeadPrefix,
	}))
	pConv, _ := conversation(pChat, pTools)
	deadSess.baseDigest = messagesDigest(pConv.Messages)
	deadSess.toolsDigest = toolsDigest(pTools)
	deadSess.pending = []pendingToolExec{{CallID: "toolu_dead", Name: "lookup", ExecID: 99, ExecIDStr: "e99"}}
	p.sessions.park(deadSess)
	go func() {
		next := <-deadSess.resumeCh
		next.events <- runEvent{err: errParkedFallback}
		close(next.events)
	}()

	mDead := append(mDeadPrefix,
		map[string]any{"role": "assistant", "content": []any{map[string]any{"type": "tool_use", "id": "toolu_dead", "name": "lookup", "input": map[string]any{"k": "z"}}}},
		map[string]any{"role": "user", "content": []any{map[string]any{"type": "tool_result", "tool_use_id": "toolu_dead", "content": "res"}}},
	)
	resDead, _ := callClaude(mDead)
	if str(object(array(resDead["content"])[0])["text"]) != "fresh-fallback-ok" {
		t.Fatalf("expected transparent fallback to fresh Run, got %v", resDead)
	}
	if runRequests.Load() != 2 {
		t.Fatalf("expected fallback to trigger 2nd /Run, got %d", runRequests.Load())
	}
}

func TestCheckpointResumeActionAndFallback(t *testing.T) {
	var runNum atomic.Int32
	var turn2HadCheckpointPrefix atomic.Bool
	var turn2GotRetainedBlob atomic.Bool

	srvBlobID := bytes.Repeat([]byte{0x42}, 32)
	srvBlobVal := []byte(`{"role":"assistant","content":[{"type":"text","text":"remembered"}]}`)

	srv, _ := newH2TestServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "GetServerConfig") {
			_, _ = w.Write([]byte(`{}`))
			return
		}
		if !strings.HasSuffix(r.URL.Path, "/agent.v1.AgentService/Run") {
			http.NotFound(w, r)
			return
		}
		n := runNum.Add(1)
		f0, _, err := readConnectFrame(r.Body)
		if err != nil {
			return
		}
		outer := mustFields(t, f0)
		runFs := mustFields(t, pbGet(outer, 1).data)
		stateBytes := pbGet(runFs, 1).data

		w.Header().Set("Content-Type", "application/connect+proto")
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)

		if n == 1 {
			// Turn 1: send KV_SET_BLOB + text + Checkpoint (containing marker field 39=7) + TurnEnded
			setArgs := append(testUint(1, 5), wireBytes(3, append(wireBytes(1, srvBlobID), wireBytes(2, srvBlobVal)...))...)
			_, _ = w.Write(wireFrame(wireBytes(4, setArgs), 0))
			flusher.Flush()
			_, _, _ = readConnectFrame(r.Body) // ACK

			_, _ = w.Write(wireFrame(wireBytes(1, wireBytes(1, wireBytes(1, []byte("remembered")))), 0))
			cp := protobuf(nil).bytes(1, srvBlobID).uint(10, 1).uint(39, 7)
			_, _ = w.Write(wireFrame(wireBytes(3, cp), 0))
			_, _ = w.Write(wireFrame(wireBytes(1, wireBytes(14, protobuf(nil).uint(1, 100).uint(2, 5))), 0))
			_, _ = w.Write(wireFrame([]byte(`{}`), 2))
			flusher.Flush()
			return
		}

		if n == 2 {
			// Verify Turn 2 preserved checkpoint marker field 39=7 and appended new f1 & f8!
			sfs := mustFields(t, stateBytes)
			if pbNum(sfs, 39) == 7 {
				turn2HadCheckpointPrefix.Store(true)
			}
			// Ask client for the server-written blob from Turn 1!
			ask := append(testUint(1, 6), wireBytes(2, wireBytes(1, srvBlobID))...)
			_, _ = w.Write(wireFrame(wireBytes(4, ask), 0))
			flusher.Flush()
			reply, _, rerr := readConnectFrame(r.Body)
			if rerr == nil {
				kv := mustFields(t, pbGet(mustFields(t, reply), 3).data)
				res := mustFields(t, pbGet(kv, 2).data)
				if b := pbGet(res, 1); b != nil && bytes.Equal(b.data, srvBlobVal) {
					turn2GotRetainedBlob.Store(true)
				}
			}
			_, _ = w.Write(wireFrame(wireBytes(1, wireBytes(1, wireBytes(1, []byte("checkpoint-hit")))), 0))
			cp2 := protobuf(nil).bytes(1, srvBlobID).uint(10, 1).uint(39, 8)
			_, _ = w.Write(wireFrame(wireBytes(3, cp2), 0))
			_, _ = w.Write(wireFrame(wireBytes(1, wireBytes(14, protobuf(nil).uint(1, 120).uint(2, 6).uint(3, 100))), 0))
			_, _ = w.Write(wireFrame([]byte(`{}`), 2))
			flusher.Flush()
			return
		}

		if n == 3 {
			// Turn 3 checkpoint fails BEFORE first output -> client must delete checkpoint and fall back to run #4!
			_, _ = w.Write(wireFrame([]byte(`{"error":{"code":"invalid_argument","message":"stale checkpoint"}}`), 2))
			flusher.Flush()
			return
		}

		// Run #4: fresh stateless fallback succeeds!
		_, _ = w.Write(wireFrame(wireBytes(1, wireBytes(1, wireBytes(1, []byte("stateless-fallback")))), 0))
		_, _ = w.Write(wireFrame(wireBytes(1, wireBytes(14, protobuf(nil).uint(1, 150).uint(2, 8))), 0))
		_, _ = w.Write(wireFrame([]byte(`{}`), 2))
		flusher.Flush()
	}))

	p := newTestRuntime(t)
	attachTestServer(p, srv)
	p.agentEndpoints[digest("synthetic-host-token")] = agentEndpointCache{url: srv.URL, at: time.Now(), listed: true}
	host := newSyntheticHost(t, "cp-ctx")

	callTurn := func(messages []any) (string, string) {
		body := map[string]any{
			"model":      "cursor/fixture-model",
			"max_tokens": 256,
			"metadata":   map[string]any{"user_id": "u_account__session_cp1"},
			"messages":   messages,
		}
		req, _ := json.Marshal(map[string]any{
			"host_callback_id": host.context,
			"StorageJSON":      syntheticCredentials(),
			"Format":           "claude",
			"Model":            "cursor/fixture-model",
			"AuthID":           "acct-cp",
			"Payload":          base64.StdEncoding.EncodeToString(encodeJSON(body)),
		})
		raw := dispatch(p, "executor.execute", req, host.call)
		var env struct {
			OK     bool `json:"ok"`
			Result struct {
				Payload []byte
				Headers http.Header
			}
		}
		if err := json.Unmarshal(raw, &env); err != nil || !env.OK {
			t.Fatalf("execute failed: %s", raw)
		}
		obj, _ := jsonObject(env.Result.Payload)
		return str(object(array(obj["content"])[0])["text"]), env.Result.Headers.Get("X-Cursor-Continuity")
	}

	// Turn 1
	m1 := []any{map[string]any{"role": "user", "content": "remember alpha"}}
	txt1, _ := callTurn(m1)
	if txt1 != "remembered" {
		t.Fatalf("turn 1 unexpected: %q", txt1)
	}

	// Turn 2 (checkpoint resume!)
	m2 := append(m1,
		map[string]any{"role": "assistant", "content": []any{map[string]any{"type": "text", "text": "remembered"}}},
		map[string]any{"role": "user", "content": "what did I say?"},
	)
	txt2, hdr2 := callTurn(m2)
	if txt2 != "checkpoint-hit" || !strings.Contains(hdr2, "checkpoint") {
		t.Fatalf("turn 2 expected checkpoint-hit, got txt=%q hdr=%q", txt2, hdr2)
	}
	if !turn2HadCheckpointPrefix.Load() || !turn2GotRetainedBlob.Load() {
		t.Fatalf("turn 2 did not preserve checkpoint prefix (%v) or retained blob (%v)", turn2HadCheckpointPrefix.Load(), turn2GotRetainedBlob.Load())
	}

	// Turn 3 (checkpoint fails pre-output -> transparent fallback to stateless Run #4!)
	m3 := append(m2,
		map[string]any{"role": "assistant", "content": []any{map[string]any{"type": "text", "text": "checkpoint-hit"}}},
		map[string]any{"role": "user", "content": "another question"},
	)
	txt3, _ := callTurn(m3)
	if txt3 != "stateless-fallback" {
		t.Fatalf("turn 3 fallback failed: %q", txt3)
	}
	if runNum.Load() != 4 {
		t.Fatalf("expected 4 runs total (T1 + T2 cp + T3 cp fail + T3 fallback), got %d", runNum.Load())
	}
}

func TestNativeClaudeFormatFixesAndStreamingSSE(t *testing.T) {
	// 1. Verify registration capabilities & version 0.2.0
	reg := registration().(map[string]any)
	meta := reg["metadata"].(map[string]any)
	if meta["Version"] != "0.2.0" {
		t.Fatalf("expected version 0.2.0, got %v", meta["Version"])
	}
	caps := reg["capabilities"].(map[string]any)
	inFmts := caps["executor_input_formats"].([]string)
	outFmts := caps["executor_output_formats"].([]string)
	if strings.Join(inFmts, ",") != "openai,claude" || strings.Join(outFmts, ",") != "openai,claude" {
		t.Fatalf("unexpected formats: in=%v out=%v", inFmts, outFmts)
	}

	// 2. Adaptive thinking without explicit output_config.effort MUST stay default ("", resolving to medium), NOT xhigh!
	rawAdaptive := []byte(`{
		"model": "cursor/claude-opus-5-5@1m",
		"max_tokens": 1024,
		"system": [{"type": "text", "text": "Be concise."}],
		"thinking": {"type": "adaptive"},
		"speed": "fast",
		"service_tier": "priority",
		"metadata": {"user_id": "user_deadbeef_account__session_sess-999"},
		"tools": [{
			"name": "bash",
			"description": "run cmd",
			"input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}, "additionalProperties": false}
		}],
		"messages": [
			{"role": "user", "content": "hi"},
			{"role": "assistant", "content": [
				{"type": "thinking", "thinking": "let me think", "signature": "cps1.abc123"},
				{"type": "tool_use", "id": "toolu_1", "name": "bash", "input": {"cmd": "ls"}}
			]},
			{"role": "user", "content": [
				{"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "permission denied"}], "is_error": true}
			]}
		]
	}`)
	chat, tools, err := parseClaudeRequest(rawAdaptive)
	if err != nil {
		t.Fatal(err)
	}
	if chat.ReasoningEffort != "" {
		t.Fatalf("adaptive without output_config.effort blew up to %q (want empty/default)", chat.ReasoningEffort)
	}
	if chat.ServiceTier != "" {
		t.Fatalf("expected fast=false constraint (empty ServiceTier), got %q", chat.ServiceTier)
	}
	if chat.PromptCacheKey != "sess-999" {
		t.Fatalf("expected extracted session ID sess-999, got %q", chat.PromptCacheKey)
	}
	if len(tools) != 1 || !strings.Contains(tools[0].SchemaText, `"additionalProperties":false`) {
		t.Fatalf("raw input_schema was mutated or lost: %+v", tools)
	}
	conv, err := conversation(chat, tools)
	if err != nil {
		t.Fatal(err)
	}
	joinedConv := string(bytes.Join(conv.Messages, []byte("\n")))
	if !strings.Contains(joinedConv, `"text":"let me think","type":"reasoning"`) {
		t.Fatalf("assistant thinking block was dropped: %s", joinedConv)
	}
	if !strings.Contains(joinedConv, `"isError":true`) {
		t.Fatalf("tool_result.is_error was dropped: %s", joinedConv)
	}

	// Explicit output_config.effort maps cleanly
	rawExplicit := []byte(`{"model":"m","thinking":{"type":"adaptive"},"output_config":{"effort":"high"},"messages":[{"role":"user","content":"hi"}]}`)
	chatExp, _, err := parseClaudeRequest(rawExplicit)
	if err != nil || chatExp.ReasoningEffort != "high" {
		t.Fatalf("explicit effort failed: %q err=%v", chatExp.ReasoningEffort, err)
	}

	// 3. Test Anthropic SSE stream output (thinking + cps1. signature + text + tool_use + message_delta usage + message_stop)
	srv, _ := newH2TestServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "GetServerConfig") {
			_, _ = w.Write([]byte(`{}`))
			return
		}
		_, _, _ = readConnectFrame(r.Body)
		w.Header().Set("Content-Type", "application/connect+proto")
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)
		_, _ = w.Write(wireFrame(wireBytes(1, wireBytes(4, wireBytes(1, []byte("deep thought")))), 0))
		_, _ = w.Write(wireFrame(wireBytes(1, wireBytes(1, wireBytes(1, []byte("final text")))), 0))
		f31 := protobuf(nil).text(1, "mc").uint(2, 2000).uint(3, 80).uint(4, 1500).uint(5, 300).uint(6, 30)
		_, _ = w.Write(wireFrame(wireBytes(1, wireBytes(31, f31)), 0))
		_, _ = w.Write(wireFrame(wireBytes(1, wireBytes(14, protobuf(nil).uint(1, 2000).uint(2, 80).uint(3, 1500).uint(4, 300).uint(5, 30))), 0))
		_, _ = w.Write(wireFrame([]byte(`{}`), 2))
		flusher.Flush()
	}))

	p := newTestRuntime(t)
	attachTestServer(p, srv)
	p.agentEndpoints[digest("synthetic-host-token")] = agentEndpointCache{url: srv.URL, at: time.Now(), listed: true}
	host := newSyntheticHost(t, "claude-sse-ctx")

	req, _ := json.Marshal(map[string]any{
		"host_callback_id": host.context,
		"StorageJSON":      syntheticCredentials(),
		"Format":           "claude",
		"Model":            "cursor/claude-opus-5-5@1m",
		"Payload":          base64.StdEncoding.EncodeToString([]byte(`{"model":"cursor/claude-opus-5-5@1m","max_tokens":100,"messages":[{"role":"user","content":"hi"}]}`)),
		"stream_id":        "csse-1",
	})
	raw := dispatch(p, "executor.execute_stream", req, host.call)
	if !strings.Contains(string(raw), `"ok":true`) {
		t.Fatalf("claude execute_stream failed: %s", raw)
	}
	select {
	case <-host.closed:
	case <-time.After(2 * time.Second):
		t.Fatal("claude SSE stream did not close")
	}
	host.mu.Lock()
	sse := string(host.chunks)
	host.mu.Unlock()
	for _, want := range []string{
		"event: message_start",
		`"type":"thinking"`,
		`"thinking":"deep thought","type":"thinking_delta"`,
		`"signature":"cps1.`,
		`"type":"signature_delta"`,
		`"text":"final text","type":"text_delta"`,
		"event: message_delta",
		`"input_tokens":200`,
		`"cache_read_input_tokens":1500`,
		`"cache_creation_input_tokens":300`,
		`"output_tokens":80`,
		`"stop_reason":"end_turn"`,
		"event: message_stop",
	} {
		if !strings.Contains(sse, want) {
			t.Fatalf("claude SSE missing %q:\n%s", want, sse)
		}
	}
	if strings.Contains(sse, "[DONE]") {
		t.Fatalf("claude SSE must not emit OpenAI [DONE]: %s", sse)
	}

	// 4. Test executor.count_tokens for both claude and openai formats!
	ctReq, _ := json.Marshal(map[string]any{
		"Format":  "claude",
		"Payload": base64.StdEncoding.EncodeToString([]byte(`{"model":"cursor/claude-opus-5-5@1m","messages":[{"role":"user","content":"hello world from count tokens"}]}`)),
	})
	ctRaw := dispatch(p, "executor.count_tokens", ctReq, nil)
	var ctEnv struct {
		OK     bool `json:"ok"`
		Result struct{ Payload []byte }
	}
	if err := json.Unmarshal(ctRaw, &ctEnv); err != nil || !ctEnv.OK {
		t.Fatalf("count_tokens failed: %s", ctRaw)
	}
	ctObj, _ := jsonObject(ctEnv.Result.Payload)
	if num(ctObj["input_tokens"]) <= 0 {
		t.Fatalf("expected positive input_tokens, got %s", ctEnv.Result.Payload)
	}
}

func TestSessionStoreBoundsAndCheckpointLRU(t *testing.T) {
	now := time.Now()
	ss := newSessionStore(func() time.Time { return now })
	canceled := 0
	for i := 0; i < maxParkedSessionsPerAccount+5; i++ {
		ss.park(&parkedSession{
			key:     fmt.Sprintf("k-%d", i),
			authID:  "acct-1",
			pending: []pendingToolExec{{CallID: fmt.Sprintf("c-%d", i)}},
			cancel:  func() { canceled++ },
		})
		now = now.Add(time.Second)
	}
	if ss.len() != maxParkedSessionsPerAccount {
		t.Fatalf("expected per-account cap %d, got %d", maxParkedSessionsPerAccount, ss.len())
	}
	if canceled != 5 {
		t.Fatalf("expected 5 evicted sessions canceled, got %d", canceled)
	}
	ss.closeAll()
	if ss.len() != 0 {
		t.Fatalf("expected 0 sessions after closeAll, got %d", ss.len())
	}

	// Verify checkpoint LRU eviction by count and bytes
	cs := newCheckpointStore(func() time.Time { return now })
	for i := 0; i < maxCheckpointEntries+4; i++ {
		sum := sha256.Sum256([]byte(fmt.Sprintf("cp-%d", i)))
		cs.put(&checkpointEntry{
			authID:         "acct-1",
			conversationID: fmt.Sprintf("cid-%d", i),
			checkpointRaw:  sum[:],
			blobs:          map[string][]byte{hex.EncodeToString(sum[:]): []byte("blob")},
		})
		now = now.Add(time.Second)
	}
	if cs.len() != maxCheckpointEntries {
		t.Fatalf("expected checkpoint cap %d, got %d", maxCheckpointEntries, cs.len())
	}
	// Verify TTFTBreakdown decoding doesn't panic and captures doubles
	var st runState
	var buf [8]byte
	binary.LittleEndian.PutUint64(buf[:], 0x408f400000000000) // 1000.0
	st.handleTTFTBreakdown(protobuf(nil).double(1, 1234.5).double(4, 678.0))
	if st.ttft.serverFirstTokenMs != 1234.5 || st.ttft.providerTTFTMs != 678.0 {
		t.Fatalf("unexpected ttft breakdown: %+v", st.ttft)
	}
}
