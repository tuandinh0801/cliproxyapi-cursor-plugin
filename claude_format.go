package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"strings"
)

type claudeRequest struct {
	Model        string            `json:"model"`
	System       any               `json:"system"`
	Messages     []map[string]any  `json:"messages"`
	Tools        []json.RawMessage `json:"tools"`
	ToolChoice   any               `json:"tool_choice"`
	MaxTokens    int               `json:"max_tokens"`
	Thinking     *claudeThinking   `json:"thinking"`
	OutputConfig *claudeOutputCfg  `json:"output_config"`
	Metadata     map[string]any    `json:"metadata"`
	Speed        string            `json:"speed"`
	ServiceTier  string            `json:"service_tier"`
	Stream       bool              `json:"stream"`
}

type claudeThinking struct {
	Type         string `json:"type"`
	BudgetTokens int    `json:"budget_tokens"`
}

type claudeOutputCfg struct {
	Effort string `json:"effort"`
}

func isClaudeFormat(format string) bool {
	switch strings.ToLower(strings.TrimSpace(format)) {
	case "claude", "anthropic", "messages":
		return true
	default:
		return false
	}
}

func claudeThinkingSignature(thinking string) string {
	return "cps1." + digest("spx-cursor-thinking\x00" + thinking)[:48]
}

func extractClaudeSessionID(metadata map[string]any) string {
	if metadata == nil {
		return ""
	}
	userID := strings.TrimSpace(str(metadata["user_id"]))
	if userID == "" {
		return ""
	}
	if idx := strings.Index(userID, "_session_"); idx >= 0 {
		if sid := strings.TrimSpace(userID[idx+len("_session_"):]); sid != "" {
			return sid
		}
	}
	if strings.HasPrefix(userID, "{") {
		if obj, err := jsonObject([]byte(userID)); err == nil {
			for _, k := range []string{"session_id", "sessionId", "conversation_id"} {
				if sid := strings.TrimSpace(str(obj[k])); sid != "" {
					return sid
				}
			}
		}
	}
	return userID
}

func claudeReasoningEffort(req claudeRequest) string {
	explicit := ""
	if req.OutputConfig != nil {
		explicit = strings.ToLower(strings.TrimSpace(req.OutputConfig.Effort))
	}
	if req.Thinking == nil {
		return explicit
	}
	switch strings.ToLower(strings.TrimSpace(req.Thinking.Type)) {
	case "adaptive", "auto":
		// Fix CPA translator regression: adaptive without explicit output_config.effort
		// keeps Opus default ("medium") instead of blowing up to "xhigh".
		return explicit
	case "enabled":
		if req.Thinking.BudgetTokens > 0 {
			switch {
			case req.Thinking.BudgetTokens <= 4096:
				return "low"
			case req.Thinking.BudgetTokens <= 16384:
				return "medium"
			case req.Thinking.BudgetTokens <= 32768:
				return "high"
			default:
				return "xhigh"
			}
		}
		return explicit
	case "disabled":
		return "none"
	default:
		return explicit
	}
}

func claudeSystemText(v any) string {
	if s, ok := v.(string); ok {
		return s
	}
	var parts []string
	for _, raw := range array(v) {
		block := object(raw)
		if str(block["type"]) == "text" {
			if txt := str(block["text"]); txt != "" {
				parts = append(parts, txt)
			}
		}
	}
	return strings.Join(parts, "\n\n")
}

func claudeToolResultText(content any) string {
	if s, ok := content.(string); ok {
		return s
	}
	var parts []string
	for _, raw := range array(content) {
		block := object(raw)
		switch str(block["type"]) {
		case "text":
			if txt := str(block["text"]); txt != "" {
				parts = append(parts, txt)
			}
		case "image":
			parts = append(parts, "[image]")
		default:
			if len(block) > 0 {
				parts = append(parts, string(encodeJSON(block)))
			}
		}
	}
	return strings.Join(parts, "\n")
}

// parseClaudeRequest converts a native Anthropic /v1/messages payload directly into
// chatRequest + tools without going through CPA's lossy claude<->openai translator.
func parseClaudeRequest(raw []byte) (chatRequest, []chatTool, error) {
	var creq claudeRequest
	if err := json.Unmarshal(raw, &creq); err != nil {
		return chatRequest{}, nil, failure(400, "Invalid Anthropic messages request: %v", err)
	}
	if len(creq.Messages) == 0 {
		return chatRequest{}, nil, failure(400, "Expected a nonempty messages array")
	}

	chat := chatRequest{
		Model:           creq.Model,
		ReasoningEffort: claudeReasoningEffort(creq),
		// Per user constraint (#24): strictly keep fast=false (do NOT map speed:"fast" or service_tier to fast=true).
		ServiceTier:    "",
		PromptCacheKey: extractClaudeSessionID(creq.Metadata),
	}

	if sys := claudeSystemText(creq.System); sys != "" {
		chat.Messages = append(chat.Messages, map[string]any{
			"role":    "system",
			"content": sys,
		})
	}

	for _, msg := range creq.Messages {
		role := str(msg["role"])
		switch role {
		case "assistant":
			if text, ok := msg["content"].(string); ok {
				if text != "" {
					chat.Messages = append(chat.Messages, map[string]any{"role": "assistant", "content": text})
				}
				continue
			}
			var texts, thinkings []string
			var toolCalls []any
			for _, rawBlock := range array(msg["content"]) {
				block := object(rawBlock)
				switch str(block["type"]) {
				case "thinking":
					if t := str(block["thinking"]); t != "" {
						thinkings = append(thinkings, t)
					}
				case "text":
					if t := str(block["text"]); t != "" {
						texts = append(texts, t)
					}
				case "tool_use":
					id := str(block["id"])
					name := str(block["name"])
					input := block["input"]
					if input == nil {
						input = map[string]any{}
					}
					toolCalls = append(toolCalls, map[string]any{
						"id":   id,
						"type": "function",
						"function": map[string]any{
							"name":      name,
							"arguments": string(encodeJSON(input)),
						},
					})
				}
			}
			out := map[string]any{"role": "assistant", "content": strings.Join(texts, "")}
			if len(thinkings) > 0 {
				out["reasoning_content"] = strings.Join(thinkings, "\n\n")
			}
			if len(toolCalls) > 0 {
				out["tool_calls"] = toolCalls
			}
			chat.Messages = append(chat.Messages, out)

		case "user":
			if text, ok := msg["content"].(string); ok {
				chat.Messages = append(chat.Messages, map[string]any{"role": "user", "content": text})
				continue
			}
			var toolResults []map[string]any
			var userParts []any
			for _, rawBlock := range array(msg["content"]) {
				block := object(rawBlock)
				switch str(block["type"]) {
				case "tool_result":
					isErr := block["is_error"] == true
					toolResults = append(toolResults, map[string]any{
						"role":         "tool",
						"tool_call_id": str(block["tool_use_id"]),
						"content":      claudeToolResultText(block["content"]),
						"is_error":     isErr,
					})
				case "text":
					if t := str(block["text"]); t != "" {
						userParts = append(userParts, map[string]any{"type": "text", "text": t})
					}
				case "image":
					src := object(block["source"])
					switch str(src["type"]) {
					case "base64":
						mt := str(src["media_type"])
						if mt == "" {
							mt = "image/png"
						}
						dataURL := "data:" + mt + ";base64," + str(src["data"])
						userParts = append(userParts, map[string]any{"type": "image_url", "image_url": map[string]any{"url": dataURL}})
					case "url":
						userParts = append(userParts, map[string]any{"type": "image_url", "image_url": map[string]any{"url": str(src["url"])}})
					}
				case "document":
					userParts = append(userParts, map[string]any{"type": "file", "file": map[string]any{"filename": str(block["title"])}})
				}
			}
			for _, tr := range toolResults {
				chat.Messages = append(chat.Messages, tr)
			}
			if len(userParts) > 0 {
				chat.Messages = append(chat.Messages, map[string]any{"role": "user", "content": userParts})
			}
		}
	}

	// Parse tools preserving raw input_schema without mutation.
	toolChoiceType := ""
	onlyTool := ""
	if tc := object(creq.ToolChoice); tc != nil {
		toolChoiceType = strings.ToLower(str(tc["type"]))
		if toolChoiceType == "tool" {
			onlyTool = str(tc["name"])
		}
	} else if s, ok := creq.ToolChoice.(string); ok {
		toolChoiceType = strings.ToLower(s)
	}

	tools := []chatTool{}
	if toolChoiceType != "none" {
		for _, rawTool := range creq.Tools {
			var parsed struct {
				Type        string          `json:"type"`
				Name        string          `json:"name"`
				Description string          `json:"description"`
				InputSchema json.RawMessage `json:"input_schema"`
			}
			if json.Unmarshal(rawTool, &parsed) != nil || parsed.Name == "" {
				continue
			}
			if onlyTool != "" && parsed.Name != onlyTool {
				continue
			}
			var schema map[string]any
			schemaText := `{"type":"object","properties":{}}`
			if len(parsed.InputSchema) > 0 {
				_ = json.Unmarshal(parsed.InputSchema, &schema)
				var compacted bytes.Buffer
				if json.Compact(&compacted, parsed.InputSchema) == nil && compacted.Len() > 0 {
					schemaText = compacted.String()
				}
			}
			if schema == nil {
				schema = map[string]any{"type": "object", "properties": map[string]any{}}
			}
			tools = append(tools, chatTool{
				Name:        parsed.Name,
				Description: parsed.Description,
				Schema:      schema,
				SchemaText:  schemaText,
			})
		}
	}

	return chat, tools, nil
}

func uint64Of(v any) uint64 {
	switch n := v.(type) {
	case uint64:
		return n
	case int64:
		if n > 0 {
			return uint64(n)
		}
	case int:
		if n > 0 {
			return uint64(n)
		}
	case float64:
		if n > 0 {
			return uint64(n)
		}
	}
	return 0
}

// claudeUsageFromRunUsage maps Cursor usage (where prompt_tokens is total input
// including cached tokens) into Anthropic Messages API independent usage fields.
func claudeUsageFromRunUsage(usage map[string]any) map[string]any {
	totalInput := uint64Of(usage["prompt_tokens"])
	output := uint64Of(usage["completion_tokens"])
	var cacheRead, cacheWrite, reasoning uint64
	if details := object(usage["prompt_tokens_details"]); details != nil {
		cacheRead = uint64Of(details["cached_tokens"])
		cacheWrite = uint64Of(details["cache_write_tokens"])
	}
	if details := object(usage["completion_tokens_details"]); details != nil {
		reasoning = uint64Of(details["reasoning_tokens"])
	}
	var uncachedInput uint64
	if totalInput > cacheRead+cacheWrite {
		uncachedInput = totalInput - cacheRead - cacheWrite
	}
	out := map[string]any{
		"input_tokens":                uncachedInput,
		"cache_creation_input_tokens": cacheWrite,
		"cache_read_input_tokens":     cacheRead,
		"output_tokens":               output,
	}
	if reasoning > 0 {
		out["output_tokens_details"] = map[string]any{"thinking_tokens": reasoning}
	}
	return out
}

func claudeStopReason(stop string, hasTools bool) string {
	if hasTools || stop == "tool_calls" {
		return "tool_use"
	}
	return "end_turn"
}

func formatClaudeSSE(eventName string, payload any) []byte {
	return append(append([]byte("event: "+eventName+"\ndata: "), encodeJSON(payload)...), []byte("\n\n")...)
}

func streamClaudeReply(s *requestScope, streamID string, events <-chan runEvent, first runEvent, id, model string) {
	defer s.close()
	closeStream := func(err error) {
		fields := map[string]any{"stream_id": streamID}
		if err != nil {
			fields["error"] = err.Error()
		}
		_ = s.call("host.stream.close", fields, nil)
	}
	emitEvent := func(name string, payload any) error {
		return s.call("host.stream.emit", map[string]any{
			"stream_id": streamID,
			"payload":   formatClaudeSSE(name, payload),
		}, nil)
	}

	// Emit message_start
	if err := emitEvent("message_start", map[string]any{
		"type": "message_start",
		"message": map[string]any{
			"id":            id,
			"type":          "message",
			"role":          "assistant",
			"model":         model,
			"content":       []any{},
			"stop_reason":   nil,
			"stop_sequence": nil,
			"usage": map[string]any{
				"input_tokens":                0,
				"cache_creation_input_tokens": 0,
				"cache_read_input_tokens":     0,
				"output_tokens":               0,
			},
		},
	}); err != nil {
		closeStream(err)
		return
	}

	blockIdx := 0
	openKind := ""
	hasTools := false
	var thinkingBuf strings.Builder

	closeOpenBlock := func() error {
		if openKind == "" {
			return nil
		}
		if openKind == "thinking" {
			sig := claudeThinkingSignature(thinkingBuf.String())
			if err := emitEvent("content_block_delta", map[string]any{
				"type":  "content_block_delta",
				"index": blockIdx,
				"delta": map[string]any{"type": "signature_delta", "signature": sig},
			}); err != nil {
				return err
			}
			thinkingBuf.Reset()
		}
		if err := emitEvent("content_block_stop", map[string]any{
			"type":  "content_block_stop",
			"index": blockIdx,
		}); err != nil {
			return err
		}
		blockIdx++
		openKind = ""
		return nil
	}

	stopped := false
	apply := func(ev runEvent) error {
		switch {
		case ev.err != nil:
			_ = emitEvent("error", map[string]any{
				"type": "error",
				"error": map[string]any{
					"type":    "api_error",
					"message": ev.err.Error(),
				},
			})
			return ev.err
		case ev.reasoning != "":
			if openKind != "thinking" {
				if err := closeOpenBlock(); err != nil {
					return err
				}
				if err := emitEvent("content_block_start", map[string]any{
					"type":          "content_block_start",
					"index":         blockIdx,
					"content_block": map[string]any{"type": "thinking", "thinking": ""},
				}); err != nil {
					return err
				}
				openKind = "thinking"
			}
			thinkingBuf.WriteString(ev.reasoning)
			return emitEvent("content_block_delta", map[string]any{
				"type":  "content_block_delta",
				"index": blockIdx,
				"delta": map[string]any{"type": "thinking_delta", "thinking": ev.reasoning},
			})
		case ev.text != "":
			if openKind != "text" {
				if err := closeOpenBlock(); err != nil {
					return err
				}
				if err := emitEvent("content_block_start", map[string]any{
					"type":          "content_block_start",
					"index":         blockIdx,
					"content_block": map[string]any{"type": "text", "text": ""},
				}); err != nil {
					return err
				}
				openKind = "text"
			}
			return emitEvent("content_block_delta", map[string]any{
				"type":  "content_block_delta",
				"index": blockIdx,
				"delta": map[string]any{"type": "text_delta", "text": ev.text},
			})
		case ev.tool != nil:
			if err := closeOpenBlock(); err != nil {
				return err
			}
			hasTools = true
			fn := object(ev.tool["function"])
			callID := str(ev.tool["id"])
			name := str(fn["name"])
			argsJSON := str(fn["arguments"])
			if argsJSON == "" {
				argsJSON = "{}"
			}
			if err := emitEvent("content_block_start", map[string]any{
				"type":  "content_block_start",
				"index": blockIdx,
				"content_block": map[string]any{
					"type":  "tool_use",
					"id":    callID,
					"name":  name,
					"input": map[string]any{},
				},
			}); err != nil {
				return err
			}
			if err := emitEvent("content_block_delta", map[string]any{
				"type":  "content_block_delta",
				"index": blockIdx,
				"delta": map[string]any{"type": "input_json_delta", "partial_json": argsJSON},
			}); err != nil {
				return err
			}
			if err := emitEvent("content_block_stop", map[string]any{
				"type":  "content_block_stop",
				"index": blockIdx,
			}); err != nil {
				return err
			}
			blockIdx++
			return nil
		case ev.stop != "":
			if err := closeOpenBlock(); err != nil {
				return err
			}
			stopped = true
			if err := emitEvent("message_delta", map[string]any{
				"type": "message_delta",
				"delta": map[string]any{
					"stop_reason":   claudeStopReason(ev.stop, hasTools),
					"stop_sequence": nil,
				},
				"usage": claudeUsageFromRunUsage(ev.usage),
			}); err != nil {
				return err
			}
			return emitEvent("message_stop", map[string]any{"type": "message_stop"})
		}
		return nil
	}

	if err := apply(first); err != nil {
		closeStream(err)
		return
	}
	for ev := range events {
		if err := apply(ev); err != nil {
			closeStream(err)
			return
		}
	}
	if !stopped {
		if err := closeOpenBlock(); err != nil {
			closeStream(err)
			return
		}
		if err := emitEvent("message_delta", map[string]any{
			"type": "message_delta",
			"delta": map[string]any{
				"stop_reason":   claudeStopReason("stop", hasTools),
				"stop_sequence": nil,
			},
			"usage": claudeUsageFromRunUsage(nil),
		}); err != nil {
			closeStream(err)
			return
		}
		if err := emitEvent("message_stop", map[string]any{"type": "message_stop"}); err != nil {
			closeStream(err)
			return
		}
	}
	closeStream(nil)
}

func buildClaudeResponse(id, model, reasoning, text string, calls []map[string]any, stop string, usage map[string]any) map[string]any {
	content := make([]any, 0, 2+len(calls))
	if reasoning != "" {
		content = append(content, map[string]any{
			"type":      "thinking",
			"thinking":  reasoning,
			"signature": claudeThinkingSignature(reasoning),
		})
	}
	if text != "" {
		content = append(content, map[string]any{
			"type": "text",
			"text": text,
		})
	}
	for _, call := range calls {
		fn := object(call["function"])
		var input map[string]any
		_ = json.Unmarshal([]byte(str(fn["arguments"])), &input)
		if input == nil {
			input = map[string]any{}
		}
		content = append(content, map[string]any{
			"type":  "tool_use",
			"id":    str(call["id"]),
			"name":  str(fn["name"]),
			"input": input,
		})
	}
	return map[string]any{
		"id":            id,
		"type":          "message",
		"role":          "assistant",
		"model":         model,
		"content":       content,
		"stop_reason":   claudeStopReason(stop, len(calls) > 0),
		"stop_sequence": nil,
		"usage":         claudeUsageFromRunUsage(usage),
	}
}

func (p *pluginRuntime) countTokens(req rpcRequest) (any, error) {
	if len(req.Payload) > maxWireBytes {
		return nil, failure(413, "Cursor request exceeds size limit")
	}
	rawFormat := req.Format
	if strings.TrimSpace(rawFormat) == "" && strings.TrimSpace(req.SourceFormat) != "" {
		rawFormat = req.SourceFormat
	}
	var estimate int
	if isClaudeFormat(rawFormat) {
		chat, tools, err := parseClaudeRequest(req.Payload)
		if err != nil {
			// Fall back to byte heuristic if partial/minimal payload
			estimate = max(1, (len(req.Payload)+3)/4)
		} else if conv, cerr := conversation(chat, tools); cerr == nil {
			estimate = max(1, conv.Estimate)
		} else {
			estimate = max(1, (len(req.Payload)+3)/4)
		}
		return map[string]any{
			"Payload": encodeJSON(map[string]any{"input_tokens": estimate}),
			"Headers": http.Header{"Content-Type": {"application/json"}},
		}, nil
	}
	if isChatCompletionsFormat(rawFormat) {
		var chat chatRequest
		if json.Unmarshal(req.Payload, &chat) == nil && len(chat.Messages) > 0 {
			tools := toolsOf(chat)
			if conv, cerr := conversation(chat, tools); cerr == nil {
				estimate = max(1, conv.Estimate)
			}
		}
		if estimate <= 0 {
			estimate = max(1, (len(req.Payload)+3)/4)
		}
		return map[string]any{
			"Payload": encodeJSON(map[string]any{
				"total_tokens": estimate,
				"usage":        map[string]any{"prompt_tokens": estimate},
			}),
			"Headers": http.Header{"Content-Type": {"application/json"}},
		}, nil
	}
	return nil, failure(400, "Unsupported format for count_tokens: %q", rawFormat)
}
