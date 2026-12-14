package agentcore

import (
	"encoding/json"
	"testing"

	"github.com/Autumn-27/norma/llm"
	"github.com/Autumn-27/norma/transcript"
)

func TestCleanResumedDropsOrphansEmptySignatureAndPreservesAskOperatorResume(t *testing.T) {
	// Case 1: non-trailing orphan tool_use + orphan tool_result + unsigned BlockThinking are stripped.
	msgs := []llm.Message{
		llm.UserText("start"),
		{Role: llm.RoleAssistant, Content: []llm.ContentBlock{
			{Type: llm.BlockThinking, Thinking: "unsigned", Signature: ""},
			{Type: llm.BlockThinking, Thinking: "signed", Signature: "sig1"},
			llm.TextBlock("step 1"),
			{Type: llm.BlockToolUse, ID: "orphan_use", Name: "Bash", Input: json.RawMessage(`{"command":"ls"}`)},
		}},
		{Role: llm.RoleUser, Content: []llm.ContentBlock{
			{Type: llm.BlockToolResult, ToolUseID: "orphan_res", Content: []llm.ContentBlock{llm.TextBlock("stale")}},
			llm.TextBlock("human follow-up"),
		}},
	}
	cleaned := cleanResumed(msgs, false)
	if len(cleaned) != 3 {
		t.Fatalf("expected 3 messages, got %d: %+v", len(cleaned), cleaned)
	}
	if len(cleaned[1].Content) != 2 || cleaned[1].Content[0].Signature != "sig1" {
		t.Fatalf("expected unsigned thinking + orphan tool_use stripped, got %+v", cleaned[1].Content)
	}
	for _, b := range cleaned[2].Content {
		if b.Type == llm.BlockToolResult {
			t.Fatalf("orphan tool_result was not stripped: %+v", cleaned[2])
		}
	}

	// Case 2: ask_operator pause writes synthetic "tool execution interrupted" tool_result;
	// on Resume + human message, the pair stays intact.
	dir := t.TempDir()
	store := transcript.NewStore(dir)
	sid := "ask-op-resume"
	w := store.NewWriter(sid, "")
	for _, m := range []llm.Message{
		llm.UserText("probe target"),
		{Role: llm.RoleAssistant, Content: []llm.ContentBlock{
			{Type: llm.BlockToolUse, ID: "ask_1", Name: "ask_operator", Input: json.RawMessage(`{"question":"new url?"}`)},
		}},
		{Role: llm.RoleUser, Content: []llm.ContentBlock{
			{Type: llm.BlockToolResult, ToolUseID: "ask_1", IsError: true, Content: []llm.ContentBlock{llm.TextBlock("tool execution interrupted")}},
		}},
	} {
		w.RecordMessage(m, llm.Usage{})
	}

	s := NewSession(Options{Transcript: store})
	defer s.Close()
	if err := s.Resume(sid); err != nil {
		t.Fatalf("Resume: %v", err)
	}
	if len(s.Messages()) != 3 {
		t.Fatalf("expected 3 paired messages after ask_operator resume, got %d: %+v", len(s.Messages()), s.Messages())
	}
	if len(s.Messages()[1].ToolUses()) != 1 || s.Messages()[2].Content[0].ToolUseID != "ask_1" {
		t.Fatalf("ask_operator tool_use/tool_result pair broken: %+v", s.Messages())
	}
}

// TestReplayThinkingOnResume covers Options.ReplayThinkingOnResume: OpenAI-format
// providers never sign reasoning, so the default unsigned-thinking strip would
// drop every reasoning block on resume and diverge the replayed prompt from the
// one the server last computed (defeating prefix caching). With the option set,
// the blocks survive Resume verbatim; without it, the historical strip applies.
func TestReplayThinkingOnResume(t *testing.T) {
	msgs := []llm.Message{
		llm.UserText("start"),
		{Role: llm.RoleAssistant, Content: []llm.ContentBlock{
			{Type: llm.BlockThinking, Thinking: "unsigned reasoning", Signature: ""},
			llm.TextBlock("answer"),
		}},
		llm.UserText("next"),
	}

	// Default (strip): the thinking-only block content is dropped.
	cleaned := cleanResumed(msgs, false)
	for _, b := range cleaned[1].Content {
		if b.Type == llm.BlockThinking {
			t.Fatalf("default cleanResumed must strip unsigned thinking, got %+v", cleaned[1].Content)
		}
	}
	// Replay: the unsigned thinking block is kept, byte-for-byte.
	cleaned = cleanResumed(msgs, true)
	var found bool
	for _, b := range cleaned[1].Content {
		if b.Type == llm.BlockThinking && b.Thinking == "unsigned reasoning" && b.Signature == "" {
			found = true
		}
	}
	if !found {
		t.Fatalf("ReplayThinkingOnResume must keep unsigned thinking verbatim, got %+v", cleaned[1].Content)
	}

	// End-to-end through Session.Resume with the option set on Options.
	dir := t.TempDir()
	store := transcript.NewStore(dir)
	sid := "replay-thinking-resume"
	w := store.NewWriter(sid, "")
	for _, m := range msgs {
		w.RecordMessage(m, llm.Usage{})
	}
	s := NewSession(Options{Transcript: store, ReplayThinkingOnResume: true})
	defer s.Close()
	if err := s.Resume(sid); err != nil {
		t.Fatalf("Resume: %v", err)
	}
	got := s.Messages()
	if len(got) != len(msgs) {
		t.Fatalf("expected %d messages after resume, got %d: %+v", len(msgs), len(got), got)
	}
	var kept bool
	for _, b := range got[1].Content {
		if b.Type == llm.BlockThinking && b.Thinking == "unsigned reasoning" {
			kept = true
		}
	}
	if !kept {
		t.Fatalf("Resume with ReplayThinkingOnResume dropped the reasoning block: %+v", got[1].Content)
	}
}
