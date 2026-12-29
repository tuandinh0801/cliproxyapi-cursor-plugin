package main

import (
	"context"
	"errors"
	"sort"
	"strings"
	"sync"
	"time"
)

const (
	maxParkedSessionsTotal      = 64
	maxParkedSessionsPerAccount = 16
	parkedSessionIdleTTL        = 90 * time.Second
)

var errParkedFallback = errors.New("parked cursor session unavailable; fallback to fresh run")

type pendingToolExec struct {
	CallID    string
	Name      string
	ArgsJSON  string
	ExecID    uint64
	ExecIDStr string
}

type toolResultInput struct {
	Text    string
	IsError bool
}

type toolContinuation struct {
	CallIDs      []string
	CallsByID    map[string]string // callID -> toolName
	Results      map[string]toolResultInput
	BaseMessages [][]byte
	BaseDigest   string
}

type sessionResume struct {
	ctx            context.Context
	results        map[string]toolResultInput
	events         chan runEvent
	baseMessages   [][]byte
	baseDigest     string
	conversationID string
	estimate       int
}

type parkedSession struct {
	key         string
	authID      string
	tokenDigest string
	modelID     string
	modelMax    bool
	modelParams string
	toolsDigest string
	baseDigest  string
	pending     []pendingToolExec
	pendingByID map[string]pendingToolExec
	createdAt   time.Time
	resumeCh    chan *sessionResume
	cancel      context.CancelFunc
}

type sessionStore struct {
	mu       sync.Mutex
	closed   bool
	sessions map[string]*parkedSession
	now      func() time.Time
}

func newSessionStore(now func() time.Time) *sessionStore {
	if now == nil {
		now = time.Now
	}
	return &sessionStore{
		sessions: make(map[string]*parkedSession),
		now:      now,
	}
}

func parkedSessionKey(authID, modelID string, callIDs []string) string {
	sorted := append([]string(nil), callIDs...)
	sort.Strings(sorted)
	return authID + "\x00" + modelID + "\x00" + strings.Join(sorted, ",")
}

func modelParamsKey(m modelResolution) string {
	if len(m.Params) == 0 {
		return ""
	}
	parts := make([]string, len(m.Params))
	for i, p := range m.Params {
		parts[i] = p.ID + "=" + p.Value
	}
	sort.Strings(parts)
	return strings.Join(parts, "&")
}

func (s *sessionStore) park(sess *parkedSession) bool {
	if s == nil || sess == nil || sess.key == "" || len(sess.pending) == 0 {
		return false
	}
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return false
	}
	now := s.now()
	sess.createdAt = now
	var toCancel []context.CancelFunc

	// Purge expired sessions first.
	for k, existing := range s.sessions {
		if now.Sub(existing.createdAt) >= parkedSessionIdleTTL {
			delete(s.sessions, k)
			if existing.cancel != nil {
				toCancel = append(toCancel, existing.cancel)
			}
		}
	}
	// Replace any duplicate key.
	if old, ok := s.sessions[sess.key]; ok {
		delete(s.sessions, sess.key)
		if old.cancel != nil {
			toCancel = append(toCancel, old.cancel)
		}
	}
	// Enforce per-account cap by evicting oldest for this account.
	for s.accountCountLocked(sess.authID) >= maxParkedSessionsPerAccount {
		oldestKey := s.oldestKeyLocked(sess.authID, true)
		if oldestKey == "" {
			break
		}
		old := s.sessions[oldestKey]
		delete(s.sessions, oldestKey)
		if old != nil && old.cancel != nil {
			toCancel = append(toCancel, old.cancel)
		}
	}
	// Enforce global cap by evicting global oldest.
	for len(s.sessions) >= maxParkedSessionsTotal {
		oldestKey := s.oldestKeyLocked("", false)
		if oldestKey == "" {
			break
		}
		old := s.sessions[oldestKey]
		delete(s.sessions, oldestKey)
		if old != nil && old.cancel != nil {
			toCancel = append(toCancel, old.cancel)
		}
	}
	s.sessions[sess.key] = sess
	s.mu.Unlock()

	for _, c := range toCancel {
		c()
	}
	return true
}

func (s *sessionStore) accountCountLocked(authID string) int {
	n := 0
	for _, sess := range s.sessions {
		if sess.authID == authID {
			n++
		}
	}
	return n
}

func (s *sessionStore) oldestKeyLocked(authID string, filterAccount bool) string {
	oldestKey := ""
	var oldestTime time.Time
	for k, sess := range s.sessions {
		if filterAccount && sess.authID != authID {
			continue
		}
		if oldestKey == "" || sess.createdAt.Before(oldestTime) {
			oldestKey = k
			oldestTime = sess.createdAt
		}
	}
	return oldestKey
}

func (s *sessionStore) remove(sess *parkedSession) {
	if s == nil || sess == nil {
		return
	}
	s.mu.Lock()
	if cur, ok := s.sessions[sess.key]; ok && cur == sess {
		delete(s.sessions, sess.key)
	}
	s.mu.Unlock()
}

func (s *sessionStore) claim(
	authID, tokenDigest string,
	model modelResolution,
	toolsHash string,
	cont *toolContinuation,
	res *sessionResume,
) bool {
	if s == nil || cont == nil || res == nil || len(cont.CallIDs) == 0 {
		return false
	}
	key := parkedSessionKey(authID, model.ID, cont.CallIDs)
	paramsKey := modelParamsKey(model)

	s.mu.Lock()
	sess, ok := s.sessions[key]
	if !ok || sess == nil {
		s.mu.Unlock()
		return false
	}
	// Always remove on lookup attempt if expired or mismatched so stale entries don't linger.
	if s.now().Sub(sess.createdAt) >= parkedSessionIdleTTL {
		delete(s.sessions, key)
		s.mu.Unlock()
		if sess.cancel != nil {
			sess.cancel()
		}
		return false
	}
	if !validateParkedMatch(sess, authID, tokenDigest, model.ID, model.Max, paramsKey, toolsHash, cont) {
		delete(s.sessions, key)
		s.mu.Unlock()
		if sess.cancel != nil {
			sess.cancel()
		}
		return false
	}
	delete(s.sessions, key)
	s.mu.Unlock()

	select {
	case sess.resumeCh <- res:
		return true
	default:
		if sess.cancel != nil {
			sess.cancel()
		}
		return false
	}
}

func validateParkedMatch(
	sess *parkedSession,
	authID, tokenDigest, modelID string,
	modelMax bool,
	paramsKey, toolsHash string,
	cont *toolContinuation,
) bool {
	if sess.authID != authID || sess.tokenDigest != tokenDigest {
		return false
	}
	if sess.modelID != modelID || sess.modelMax != modelMax || sess.modelParams != paramsKey {
		return false
	}
	if sess.toolsDigest != toolsHash || sess.baseDigest != cont.BaseDigest {
		return false
	}
	if len(sess.pending) != len(cont.CallIDs) {
		return false
	}
	for _, p := range sess.pending {
		if _, hasResult := cont.Results[p.CallID]; !hasResult {
			return false
		}
		if wantName, ok := cont.CallsByID[p.CallID]; !ok || (wantName != "" && wantName != p.Name) {
			return false
		}
	}
	return true
}

func (s *sessionStore) closeAll() {
	if s == nil {
		return
	}
	s.mu.Lock()
	s.closed = true
	cancels := make([]context.CancelFunc, 0, len(s.sessions))
	for k, sess := range s.sessions {
		delete(s.sessions, k)
		if sess.cancel != nil {
			cancels = append(cancels, sess.cancel)
		}
	}
	s.mu.Unlock()
	for _, c := range cancels {
		c()
	}
}

func (s *sessionStore) len() int {
	if s == nil {
		return 0
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.sessions)
}

// buildMcpToolResultFrame encodes AgentClientMessage.exec_client_message (f2) ->
// ExecClientMessage{id=1, exec_id=15, mcp_result=11} -> McpResult{success=1} ->
// McpSuccess{content=[McpToolResultContentItem{text=1 -> McpTextContent{text=1}}], is_error=2}.
func buildMcpToolResultFrame(exec pendingToolExec, res toolResultInput) []byte {
	textContent := protobuf(nil).text(1, res.Text)
	contentItem := protobuf(nil).bytes(1, textContent)
	success := protobuf(nil).bytes(1, contentItem)
	if res.IsError {
		success = success.uint(2, 1)
	}
	mcpResult := protobuf(nil).bytes(1, success)
	execMsg := protobuf(nil).uint(1, exec.ExecID).text(15, exec.ExecIDStr).bytes(11, mcpResult)
	return protobuf(nil).bytes(2, execMsg)
}

// buildExecStreamCloseFrame encodes AgentClientMessage.exec_client_control_message (f5) ->
// ExecClientControlMessage.stream_close (f1) -> ExecClientStreamClose{id=1}.
func buildExecStreamCloseFrame(execID uint64) []byte {
	return protobuf(nil).bytes(5, protobuf(nil).bytes(1, protobuf(nil).uint(1, execID)))
}
