import Testing
import Foundation
import NovaMLXCore
import NovaMLXUtils
@testable import NovaMLXEngine

// ────────────────────────────────────────────────────────────
// Ling 3.x (Bailing V3) chat template regression suite.
//
// The model's own `chat_template.jinja` ends the generation prompt with
// `\n<think>` under a default-true `enable_thinking`, so the model's output
// starts INSIDE its reasoning and closes it with `</think>`. The engine must
// treat it as an implicit thinking model, recognise the `<role>…</role>`
// format, and must not cap the reasoning with a forced close marker.
// ────────────────────────────────────────────────────────────

@Suite("Bailing V3 (Ling 3.x) chat template", .serialized)
struct BailingTemplateTests {

    /// Verbatim copy of inclusionAI/Ling-3.2-air `chat_template.jinja`
    /// (revision ff099487); the backslash-n inside the Jinja literals stays
    /// two bytes, exactly as tokenizer_config.json carries it.
    private static let lingTemplate = #"""
{#- Bailing V3 unified chat template -#}
{#- Supports: multimodal content, enable_thinking, preserved thinking, tool calling, add_vision_id -#}

{#- ==================== thinking normalization ==================== -#}
{%- if enable_thinking is not defined %}
    {%- set enable_thinking = true %}
{%- endif %}
{%- if enable_thinking %}
    {%- set thinking_instruction = 'detailed thinking on' %}
{%- else %}
    {%- set thinking_instruction = 'detailed thinking off' %}
{%- endif %}

{#- ==================== preserved thinking normalization ==================== -#}
{%- if preserve_thinking is not defined %}
    {%- set preserve_thinking = true %}
{%- endif %}

{#- ==================== vision / video counters ==================== -#}
{%- set image_count = namespace(value=0) %}
{%- set video_count = namespace(value=0) %}

{#- ==================== render_content macro ==================== -#}
{%- macro render_content(content, do_vision_count, is_system_content=false) %}
    {%- if content is string %}
        {{- content }}
    {%- elif content is iterable and content is not mapping %}
        {%- for item in content %}
            {%- set item_type = item.type if item.type is defined else '' %}
            {%- if item_type == 'image' or (not item_type and ('image' in item or 'image_url' in item)) %}
                {%- if do_vision_count %}
                    {%- set image_count.value = image_count.value + 1 %}
                {%- endif %}
                {%- if add_vision_id is defined and add_vision_id %}
                    {{- 'Picture ' ~ image_count.value ~ ': ' }}
                {%- endif %}
                {{- '<|vision_start|><|image_pad|><|vision_end|>' }}
            {%- elif item_type == 'video' or (not item_type and 'video' in item) %}
                {%- if do_vision_count %}
                    {%- set video_count.value = video_count.value + 1 %}
                {%- endif %}
                {%- if add_vision_id is defined and add_vision_id %}
                    {{- 'Video ' ~ video_count.value ~ ': ' }}
                {%- endif %}
                {{- '<|video_start|><|video_pad|><|video_end|>' }}
            {%- elif item_type == 'text' or (not item_type and 'text' in item) %}
                {{- item.text }}
            {%- else %}
                {{- raise_exception('Unexpected item type in content list: each item must have type image/video/text.') }}
            {%- endif %}
        {%- endfor %}
    {%- elif content is none or content is undefined %}
        {{- '' }}
    {%- else %}
        {{- raise_exception('Unexpected content type: expected string, list, or none.') }}
    {%- endif %}
{%- endmacro %}

{#- ==================== messages guard ==================== -#}
{%- if not messages %}
    {{- raise_exception('No messages provided.') }}
{%- endif %}

{#- ==================== system message ==================== -#}
{{- '<role>SYSTEM</role>' }}
{%- set has_thinking_instruction = false %}
{%- if messages[0].role == 'system' %}
    {%- set system_content = render_content(messages[0].content, false, true) %}
    {%- if 'detailed thinking on' in system_content or 'detailed thinking off' in system_content %}
        {%- set has_thinking_instruction = true %}
    {%- endif %}
    {{- system_content }}
    {%- if (tools or not has_thinking_instruction) and system_content and system_content[-1] != '\n' %}
        {{- '\n' }}
    {%- endif %}
{%- endif %}
{%- if tools %}
    {{- "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>" }}
    {%- for tool in tools %}
        {{- "\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\n</tools>\n\nIf none of the functions can be used, point it out. If the given question lacks the parameters required by the function, also point it out.\nIf you need to use a function, for each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}\n<arg_key>{arg-key-1}</arg_key>\n<arg_value>{arg-value-1}</arg_value>\n<arg_key>{arg-key-2}</arg_key>\n<arg_value>{arg-value-2}</arg_value>\n...\n</tool_call>\n" }}
{%- endif %}
{%- if not has_thinking_instruction %}
    {{- thinking_instruction }}
{%- endif %}
{{- '<|role_end|>' }}

{#- ==================== multi_step_tool: find last real user query ==================== -#}
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" %}
        {%- set user_content = render_content(message.content, false) %}
        {%- if not(user_content.startswith('<tool_response>') and user_content.endswith('</tool_response>')) %}
            {%- set ns.multi_step_tool = false %}
            {%- set ns.last_query_index = index %}
        {%- endif %}
    {%- endif %}
{%- endfor %}

{#- ==================== message loop ==================== -#}
{%- for message in messages %}
    {%- if message.role == "user" %}
        {%- set content = render_content(message.content, true) %}
        {{- '<role>HUMAN</role>' + content + '<|role_end|>' }}
    {%- elif message.role == "system" %}
        {%- if not loop.first %}
            {%- set content = render_content(message.content, true, true) %}
            {{- '<role>SYSTEM</role>' + content + '<|role_end|>' }}
        {%- endif %}
    {%- elif message.role == "assistant" %}
        {%- set content = render_content(message.content, true) %}
        {%- set reasoning_content = '' %}
        {%- if message.reasoning_content is string and message.reasoning_content != '' %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- else %}
            {%- if '</think>' in content %}
                {%- set reasoning_content = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') %}
                {%- set content = content.split('</think>')[-1].lstrip('\n') %}
            {%- endif %}
        {%- endif %}
        {%- if preserve_thinking or loop.index0 > ns.last_query_index %}
            {%- if reasoning_content != '' %}
                {{- '<role>ASSISTANT</role>' + '\n<think>' + reasoning_content.strip('\n') + '</think>' + content.lstrip('\n') }}
            {%- else %}
                {{- '<role>ASSISTANT</role>\n<think></think>' + content }}
            {%- endif %}
        {%- else %}
            {{- '<role>ASSISTANT</role>\n<think></think>' + content }}
        {%- endif %}
        {%- if message.tool_calls %}
            {%- for tool_call in message.tool_calls %}
                {%- if (loop.first and content) or (not loop.first) %}
                    {{- '\n' }}
                {%- endif %}
                {%- set tc = tool_call %}
                {%- if tool_call.function %}
                    {%- set tc = tool_call.function %}
                {%- endif %}
                {{- '<tool_call>' + tc.name }}
                {%- set _args = tc.arguments %}
                {%- for k, v in _args.items() %}
                    {{- '\n<arg_key>' + k + '</arg_key>' }}
                    {{- '\n<arg_value>' }}
                    {%- if v is string %}
                        {{- v }}
                    {%- else %}
                        {{- v | tojson(ensure_ascii=False) }}
                    {%- endif %}
                    {{- '</arg_value>' }}
                {%- endfor %}
                {{- '\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|role_end|>' }}
    {%- elif message.role == "tool" %}
        {%- set content = render_content(message.content, true) %}
        {%- if loop.first or (messages[loop.index0 - 1].role != "tool") %}
            {{- '<role>OBSERVATION</role>' }}
        {%- endif %}
        {{- '\n<tool_response>\n' }}
        {{- content }}
        {{- '\n</tool_response>' }}
        {%- if loop.last or (messages[loop.index0 + 1].role != "tool") %}
            {{- '<|role_end|>' }}
        {%- endif %}
    {%- else %}
        {%- set content = render_content(message.content, true) %}
        {{- '<role>' + message.role + '</role>' + content + '<|role_end|>' }}
    {%- endif %}
{%- endfor %}

{#- ==================== generation prompt ==================== -#}
{%- if add_generation_prompt %}
    {{- '<role>ASSISTANT</role>' }}
    {%- if enable_thinking %}
        {{- '\n<think>' }}
    {%- else %}
        {{- '\n<think></think>' }}
    {%- endif %}
{%- endif %}
"""#

    private func makeFixtureModel(chatTemplate: String) throws -> String {
        let modelId = "novamlx-test-ling32-\(UUID().uuidString.prefix(8))"
        let modelDir = NovaMLXPaths.modelsDir.appendingPathComponent(modelId)
        try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
        let tokenizer: [String: Any] = ["added_tokens": [["content": "<role>"], ["content": "<|role_end|>"]]]
        try JSONSerialization.data(withJSONObject: tokenizer)
            .write(to: modelDir.appendingPathComponent("tokenizer.json"))
        try JSONSerialization.data(withJSONObject: ["chat_template": chatTemplate])
            .write(to: modelDir.appendingPathComponent("tokenizer_config.json"))
        return modelId
    }

    private func cleanupFixture(_ modelId: String) {
        try? FileManager.default.removeItem(
            at: NovaMLXPaths.modelsDir.appendingPathComponent(modelId))
    }

    @Test("generation prompt opens <think> by default → implicit thinking model")
    func implicitThinkingDetection() throws {
        let modelId = try makeFixtureModel(chatTemplate: Self.lingTemplate)
        defer { cleanupFixture(modelId) }
        #expect(ModelContainer.isImplicitThinkingModel(for: modelId))
    }

    @Test("a template whose enable_thinking defaults to false stays explicit")
    func explicitWhenThinkingOffByDefault() throws {
        // Same generation block, but no `set enable_thinking = true`: the bare
        // `if enable_thinking` branch does not render on the default path.
        let template = """
        {%- for m in messages %}{{ '<role>' ~ m.role ~ '</role>' }}{%- endfor %}
        {%- if add_generation_prompt %}{{ '<role>ASSISTANT</role>' }}
        {%- if enable_thinking %}{{ '\\n<think>' }}{%- else %}{{ '\\n<think></think>' }}{%- endif %}{%- endif %}
        """
        let modelId = try makeFixtureModel(chatTemplate: template)
        defer { cleanupFixture(modelId) }
        #expect(ModelContainer.isImplicitThinkingModel(for: modelId) == false)
    }

    @Test("format probe recognises <role>…</role> closed by <|role_end|>")
    func formatDetection() {
        let detected = ChatTemplateFormat.detectAll(from: Self.lingTemplate)
        #expect(detected.first?.format == .bailingRole)
        #expect(detected.first?.confidence ?? 0 >= 3)
    }

    @Test("no automatic thinking cap for the bailing family; an explicit budget still applies")
    func budgetPolicy() {
        #expect(ThinkingBudgetPolicy.allowsAutomaticBudget(family: .bailing, modelId: "digiflow/Ling-3.2-air-mlx") == false)
        for temperature in [Float(0), 0.7] {
            #expect(ThinkingBudgetPolicy.effectiveBudget(
                requested: nil, enableThinking: nil, family: .bailing,
                modelId: "digiflow/Ling-3.2-air-mlx", isThinkingModel: true,
                temperature: temperature, maxTokens: 2048) == nil)
        }
        #expect(ThinkingBudgetPolicy.effectiveBudget(
            requested: 512, enableThinking: nil, family: .bailing,
            modelId: "digiflow/Ling-3.2-air-mlx", isThinkingModel: true,
            temperature: 0.7, maxTokens: 2048) == 512)
    }

    @Test("implicit split: everything before </think> is reasoning, the rest is the answer")
    func parserSplit() {
        let parser = ThinkingParser(expectImplicitThinking: true)
        _ = parser.feed("The user wants three bullets about Rayleigh scattering. I will list them.")
        _ = parser.feed("</think>")
        _ = parser.feed("- Sunlight is made of every color.\n- Blue light scatters most.")
        let result = parser.finalize()
        #expect(result.thinking == "The user wants three bullets about Rayleigh scattering. I will list them.")
        #expect(result.response == "- Sunlight is made of every color.\n- Blue light scatters most.")
    }
}
