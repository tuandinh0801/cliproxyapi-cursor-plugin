package main

import (
	"encoding/json"
	"strings"
	"sync"
	"time"
)

const (
	maxCheckpointEntries = 64
	maxCheckpointBytes   = 128 << 20 // 128 MiB cap
	checkpointTTL        = 30 * time.Minute
)

type checkpointEntry struct {
	key               string
	authID            string
	tokenDigest       string
	conversationID    string
	modelID           string
	modelMax          bool
	modelParams       string
	toolsDigest       string
	inputMsgCount     int
	inputPrefixDigest string
	assistantText     string
	checkpointRaw     []byte
	blobs             map[string][]byte
	sizeBytes         int64
	updatedAt         time.Time
}

type checkpointStore struct {
	mu         sync.Mutex
	entries    map[string]*checkpointEntry
	totalBytes int64
	now        func() time.Time
}

func newCheckpointStore(now func() time.Time) *checkpointStore {
	if now == nil {
		now = time.Now
	}
	return &checkpointStore{
		entries: make(map[string]*checkpointEntry),
		now:     now,
	}
}

func checkpointKey(authID, conversationID string) string {
	return authID + "\x00" + conversationID
}

func cloneBlobMap(src map[string][]byte) (map[string][]byte, int64) {
	dst := make(map[string][]byte, len(src))
	var total int64
	for k, v := range src {
		cp := append([]byte(nil), v...)
		dst[k] = cp
		total += int64(len(k) + len(cp))
	}
	return dst, total
}

func (s *checkpointStore) put(entry *checkpointEntry) {
	if s == nil || entry == nil || entry.conversationID == "" || len(entry.checkpointRaw) == 0 {
		return
	}
	clonedBlobs, blobBytes := cloneBlobMap(entry.blobs)
	rawCopy := append([]byte(nil), entry.checkpointRaw...)
	size := int64(len(rawCopy)) + blobBytes
	if size > maxCheckpointBytes {
		return
	}

	cp := *entry
	cp.key = checkpointKey(entry.authID, entry.conversationID)
	cp.checkpointRaw = rawCopy
	cp.blobs = clonedBlobs
	cp.sizeBytes = size
	cp.assistantText = strings.TrimSpace(entry.assistantText)

	s.mu.Lock()
	defer s.mu.Unlock()

	now := s.now()
	cp.updatedAt = now

	// Purge expired entries.
	for k, e := range s.entries {
		if now.Sub(e.updatedAt) >= checkpointTTL {
			s.totalBytes -= e.sizeBytes
			delete(s.entries, k)
		}
	}
	// Replace existing entry for same key.
	if old, ok := s.entries[cp.key]; ok {
		s.totalBytes -= old.sizeBytes
		delete(s.entries, cp.key)
	}
	// Evict LRU entries until both count and byte caps fit.
	for len(s.entries) >= maxCheckpointEntries || s.totalBytes+cp.sizeBytes > maxCheckpointBytes {
		oldestKey := ""
		var oldestTime time.Time
		for k, e := range s.entries {
			if oldestKey == "" || e.updatedAt.Before(oldestTime) {
				oldestKey = k
				oldestTime = e.updatedAt
			}
		}
		if oldestKey == "" {
			break
		}
		s.totalBytes -= s.entries[oldestKey].sizeBytes
		delete(s.entries, oldestKey)
	}
	s.entries[cp.key] = &cp
	s.totalBytes += cp.sizeBytes
}

type checkpointMatch struct {
	checkpointRaw []byte
	blobs         map[string][]byte
	newUserMsgs   [][]byte
}

func (s *checkpointStore) match(
	authID, tokenDigest, conversationID string,
	model modelResolution,
	toolsHash string,
	conv chatConversation,
) (*checkpointMatch, bool) {
	if s == nil || conversationID == "" || len(conv.Messages) < 3 {
		return nil, false
	}
	key := checkpointKey(authID, conversationID)
	paramsKey := modelParamsKey(model)

	s.mu.Lock()
	defer s.mu.Unlock()

	entry, ok := s.entries[key]
	if !ok || entry == nil {
		return nil, false
	}
	now := s.now()
	if now.Sub(entry.updatedAt) >= checkpointTTL {
		s.totalBytes -= entry.sizeBytes
		delete(s.entries, key)
		return nil, false
	}
	if entry.authID != authID || entry.tokenDigest != tokenDigest {
		return nil, false
	}
	if entry.modelID != model.ID || entry.modelMax != model.Max || entry.modelParams != paramsKey {
		return nil, false
	}
	if entry.toolsDigest != toolsHash {
		return nil, false
	}
	// Turn N+1 must strictly extend Turn N's input prefix + Turn N's assistant reply + >=1 new user message.
	if len(conv.Messages) <= entry.inputMsgCount+1 {
		return nil, false
	}
	if messagesDigest(conv.Messages[:entry.inputMsgCount]) != entry.inputPrefixDigest {
		return nil, false
	}
	// Verify message at index inputMsgCount is the assistant message matching Turn N's output without tool calls.
	if !assistantMessageMatches(conv.Messages[entry.inputMsgCount], entry.assistantText) {
		return nil, false
	}
	// Verify every message strictly after the assistant message is a user message.
	newMsgs := conv.Messages[entry.inputMsgCount+1:]
	for _, raw := range newMsgs {
		if !isCanonicalUserMessage(raw) {
			return nil, false
		}
	}
	// Touch LRU timestamp and return shallow-safe copies.
	entry.updatedAt = now
	blobsCopy := make(map[string][]byte, len(entry.blobs))
	for k, v := range entry.blobs {
		blobsCopy[k] = v
	}
	return &checkpointMatch{
		checkpointRaw: append([]byte(nil), entry.checkpointRaw...),
		blobs:         blobsCopy,
		newUserMsgs:   newMsgs,
	}, true
}

func (s *checkpointStore) delete(authID, conversationID string) {
	if s == nil || conversationID == "" {
		return
	}
	key := checkpointKey(authID, conversationID)
	s.mu.Lock()
	if old, ok := s.entries[key]; ok {
		s.totalBytes -= old.sizeBytes
		delete(s.entries, key)
	}
	s.mu.Unlock()
}

func (s *checkpointStore) clear() {
	if s == nil {
		return
	}
	s.mu.Lock()
	s.entries = make(map[string]*checkpointEntry)
	s.totalBytes = 0
	s.mu.Unlock()
}

func (s *checkpointStore) len() int {
	if s == nil {
		return 0
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.entries)
}

func assistantMessageMatches(raw []byte, expectedText string) bool {
	var msg struct {
		Role    string `json:"role"`
		Content any    `json:"content"`
	}
	if json.Unmarshal(raw, &msg) != nil || msg.Role != "assistant" {
		return false
	}
	var text strings.Builder
	switch v := msg.Content.(type) {
	case string:
		text.WriteString(v)
	case []any:
		for _, item := range v {
			part := object(item)
			switch str(part["type"]) {
			case "text":
				text.WriteString(str(part["text"]))
			case "tool-call":
				// Tool-call assistant turns are handled by parked H2 or full rebuild, not simple text checkpoint append.
				return false
			}
		}
	default:
		return false
	}
	return strings.TrimSpace(text.String()) == strings.TrimSpace(expectedText)
}

func isCanonicalUserMessage(raw []byte) bool {
	var msg struct {
		Role string `json:"role"`
	}
	return json.Unmarshal(raw, &msg) == nil && msg.Role == "user"
}
