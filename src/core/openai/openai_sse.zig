const std = @import("std");
const stream_provider = @import("../agent/stream_provider.zig");
const types = @import("../shared/types.zig");

const max_event_bytes: usize = 32 * 1024 * 1024;
const max_retained_content_bytes: usize = 8 * 1024 * 1024;
const max_tool_calls: usize = 64;
const max_tool_id_bytes: usize = 512;
const max_tool_name_bytes: usize = 256;
const max_tool_arguments_bytes: usize = 4 * 1024 * 1024;
const max_total_tool_bytes: usize = 8 * 1024 * 1024;

const ToolAccumulator = struct {
    id: std.ArrayList(u8) = .empty,
    name: std.ArrayList(u8) = .empty,
    arguments: std.ArrayList(u8) = .empty,

    fn deinit(self: *@This(), alloc: std.mem.Allocator) void {
        self.id.deinit(alloc);
        self.name.deinit(alloc);
        self.arguments.deinit(alloc);
    }
};

pub fn consume(
    alloc: std.mem.Allocator,
    reader: *std.Io.Reader,
    callback_ctx: *anyopaque,
    on_content_chunk: stream_provider.StreamCallback,
    on_tool_start: ?stream_provider.ToolStartCallback,
    on_reasoning_chunk: ?stream_provider.StreamCallback,
    on_tool_input_chunk: ?stream_provider.StreamCallback,
    cancel_flag: *std.atomic.Value(bool),
    content_capture_limit: ?usize,
) !types.GatewayCompletion {
    var content: std.ArrayList(u8) = .empty;
    defer content.deinit(alloc);
    var tools: std.ArrayList(ToolAccumulator) = .empty;
    defer {
        for (tools.items) |*tool| tool.deinit(alloc);
        tools.deinit(alloc);
    }
    var finish_reason: ?types.ProviderFinishReason = null;
    var provider_error_seen = false;
    var usage: types.Usage = .{};
    var provider_failure_detail: ?[]u8 = null;
    defer if (provider_failure_detail) |detail| alloc.free(detail);
    var pending_line: std.ArrayList(u8) = .empty;
    defer pending_line.deinit(alloc);
    var total_tool_bytes: usize = 0;
    const retained_content_limit = @min(content_capture_limit orelse max_retained_content_bytes, max_retained_content_bytes);

    while (true) {
        if (cancel_flag.load(.seq_cst)) return error.Cancelled;
        const line = try readLine(alloc, reader, &pending_line) orelse break;
        defer pending_line.clearRetainingCapacity();
        const trimmed = std.mem.trim(u8, line, "\r");
        if (trimmed.len == 0 or trimmed[0] == ':') continue;
        const prefix = "data:";
        if (!std.mem.startsWith(u8, trimmed, prefix)) continue;
        const event = std.mem.trimStart(u8, trimmed[prefix.len..], " ");
        if (std.mem.eql(u8, event, "[DONE]")) break;

        var parsed = std.json.parseFromSlice(std.json.Value, alloc, event, .{}) catch |err| {
            if (err == error.OutOfMemory) return err;
            continue;
        };
        defer parsed.deinit();
        if (parsed.value != .object) continue;
        try captureError(alloc, parsed.value, &provider_failure_detail);
        if (parsed.value.object.get("error") != null) {
            provider_error_seen = true;
            finish_reason = .provider_error;
        }
        captureUsage(parsed.value, &usage);
        const choices = parsed.value.object.get("choices") orelse continue;
        if (choices != .array or choices.array.items.len == 0) continue;
        const choice = choices.array.items[0];
        if (choice != .object) continue;
        if (choice.object.get("finish_reason")) |reason| {
            if (!provider_error_seen and reason == .string) finish_reason = mapFinishReason(reason.string);
        }
        const delta = choice.object.get("delta") orelse continue;
        if (delta != .object) continue;
        if (delta.object.get("content")) |value| {
            if (value == .string and value.string.len > 0) {
                try retainContent(alloc, &content, value.string, retained_content_limit);
                on_content_chunk(callback_ctx, value.string);
            }
        }
        const reasoning = delta.object.get("reasoning_content") orelse delta.object.get("reasoning");
        if (reasoning) |value| {
            if (value == .string and value.string.len > 0) if (on_reasoning_chunk) |callback| callback(callback_ctx, value.string);
        }
        if (delta.object.get("tool_calls")) |calls| {
            if (calls != .array) continue;
            for (calls.array.items) |call| try appendToolDelta(alloc, &tools, call, &total_tool_bytes);
        }
    }

    const materialized = try materializeTools(alloc, tools.items);
    errdefer types.freeToolCallSlice(alloc, @constCast(materialized));
    emitToolCallbacks(materialized, callback_ctx, on_tool_start, on_tool_input_chunk);
    const owned_content = if (content.items.len > 0) try alloc.dupe(u8, content.items) else null;
    errdefer if (owned_content) |value| alloc.free(value);
    const owned_failure = if (provider_failure_detail) |value| try alloc.dupe(u8, value) else null;
    return .{
        .content = owned_content,
        .tool_calls = materialized,
        .finish_reason = finish_reason,
        .usage = usage,
        .provider_failure_detail = owned_failure,
    };
}

fn retainContent(alloc: std.mem.Allocator, content: *std.ArrayList(u8), chunk: []const u8, limit: usize) !void {
    const retained = chunk[0..@min(chunk.len, limit -| content.items.len)];
    try content.appendSlice(alloc, retained);
}

fn readLine(alloc: std.mem.Allocator, reader: *std.Io.Reader, pending: *std.ArrayList(u8)) !?[]const u8 {
    while (true) {
        const fragment = reader.takeDelimiter('\n') catch |err| switch (err) {
            error.StreamTooLong => {
                const buffered = reader.buffered();
                if (buffered.len == 0) return error.OpenAiSseReadStalled;
                if (buffered.len > max_event_bytes - pending.items.len) return error.OpenAiSseEventTooLarge;
                try pending.appendSlice(alloc, buffered);
                reader.tossBuffered();
                continue;
            },
            error.ReadFailed => return error.ReadFailed,
        } orelse return if (pending.items.len > 0) pending.items else null;
        if (fragment.len > max_event_bytes - pending.items.len) return error.OpenAiSseEventTooLarge;
        if (pending.items.len == 0) return fragment;
        try pending.appendSlice(alloc, fragment);
        return pending.items;
    }
}

fn appendToolDelta(
    alloc: std.mem.Allocator,
    tools: *std.ArrayList(ToolAccumulator),
    value: std.json.Value,
    total_tool_bytes: *usize,
) !void {
    if (value != .object) return;
    const index_value = value.object.get("index") orelse return;
    if (index_value != .integer or index_value.integer < 0) return;
    const index: usize = @intCast(index_value.integer);
    if (index >= max_tool_calls) return error.OpenAiToolIndexTooLarge;
    while (tools.items.len <= index) try tools.append(alloc, .{});
    const tool = &tools.items[index];
    if (value.object.get("id")) |id| if (id == .string) try updateIdentity(alloc, &tool.id, id.string, max_tool_id_bytes, total_tool_bytes);
    const function = value.object.get("function") orelse return;
    if (function != .object) return;
    if (function.object.get("name")) |name| if (name == .string) try updateIdentity(alloc, &tool.name, name.string, max_tool_name_bytes, total_tool_bytes);
    if (function.object.get("arguments")) |arguments| {
        if (arguments == .string) {
            try appendToolArguments(alloc, &tool.arguments, arguments.string, total_tool_bytes);
        }
    }
}

fn updateIdentity(
    alloc: std.mem.Allocator,
    target: *std.ArrayList(u8),
    fragment: []const u8,
    max_bytes: usize,
    total_tool_bytes: *usize,
) !void {
    if (fragment.len == 0 or std.mem.eql(u8, target.items, fragment)) return;
    if (std.mem.startsWith(u8, target.items, fragment)) return;
    if (std.mem.startsWith(u8, fragment, target.items)) {
        const added = fragment.len - target.items.len;
        if (fragment.len > max_bytes or added > max_total_tool_bytes -| total_tool_bytes.*) return error.OpenAiToolIdentityTooLarge;
        target.clearRetainingCapacity();
        try target.appendSlice(alloc, fragment);
        total_tool_bytes.* += added;
        return;
    }
    if (fragment.len > max_bytes -| target.items.len or fragment.len > max_total_tool_bytes -| total_tool_bytes.*) {
        return error.OpenAiToolIdentityTooLarge;
    }
    try target.appendSlice(alloc, fragment);
    total_tool_bytes.* += fragment.len;
}

fn appendToolArguments(alloc: std.mem.Allocator, target: *std.ArrayList(u8), fragment: []const u8, total_tool_bytes: *usize) !void {
    if (fragment.len > max_tool_arguments_bytes -| target.items.len or fragment.len > max_total_tool_bytes -| total_tool_bytes.*) {
        return error.OpenAiToolArgumentsTooLarge;
    }
    try target.appendSlice(alloc, fragment);
    total_tool_bytes.* += fragment.len;
}

fn emitToolCallbacks(
    calls: []const types.ToolCall,
    callback_ctx: *anyopaque,
    on_tool_start: ?stream_provider.ToolStartCallback,
    on_tool_input_chunk: ?stream_provider.StreamCallback,
) void {
    for (calls) |call| {
        if (on_tool_start) |callback| callback(callback_ctx, call.id, call.name, null);
        if (call.arguments_json.len > 0) if (on_tool_input_chunk) |callback| callback(callback_ctx, call.arguments_json);
    }
}

fn materializeTools(alloc: std.mem.Allocator, accumulators: []const ToolAccumulator) ![]const types.ToolCall {
    if (accumulators.len == 0) return &.{};
    const calls = try alloc.alloc(types.ToolCall, accumulators.len);
    var initialized: usize = 0;
    errdefer {
        for (calls[0..initialized]) |call| {
            alloc.free(call.id);
            alloc.free(call.name);
            alloc.free(call.arguments_json);
        }
        alloc.free(calls);
    }
    for (accumulators, 0..) |tool, index| {
        if (tool.id.items.len == 0 or tool.name.items.len == 0) return error.InvalidOpenAiToolIdentity;
        const integrity = try types.ToolArgumentIntegrity.classifySerialized(alloc, tool.arguments.items);
        const id = try alloc.dupe(u8, tool.id.items);
        errdefer alloc.free(id);
        const name = try alloc.dupe(u8, tool.name.items);
        errdefer alloc.free(name);
        const arguments = try alloc.dupe(u8, if (integrity == .valid) tool.arguments.items else "{}");
        errdefer alloc.free(arguments);
        calls[index] = .{
            .id = id,
            .name = name,
            .arguments_json = arguments,
            .argument_integrity = integrity,
        };
        initialized += 1;
    }
    return calls;
}

fn captureUsage(root: std.json.Value, usage: *types.Usage) void {
    const value = root.object.get("usage") orelse return;
    if (value != .object) return;
    usage.input_tokens = nonnegativeInteger(value.object.get("prompt_tokens"));
    usage.output_tokens = nonnegativeInteger(value.object.get("completion_tokens"));
}

fn nonnegativeInteger(value: ?std.json.Value) ?u64 {
    const actual = value orelse return null;
    return if (actual == .integer and actual.integer >= 0) @intCast(actual.integer) else null;
}

fn mapFinishReason(reason: []const u8) types.ProviderFinishReason {
    return types.ProviderFinishReason.parse_legacy(reason) orelse .other;
}

fn captureError(alloc: std.mem.Allocator, root: std.json.Value, output: *?[]u8) !void {
    if (output.* != null) return;
    const value = root.object.get("error") orelse return;
    const message = if (value == .string)
        value.string
    else if (value == .object)
        if (value.object.get("message")) |item| if (item == .string) item.string else return else return
    else
        return;
    output.* = try alloc.dupe(u8, message[0..@min(message.len, 600)]);
}

test "OpenAI SSE maps text reasoning fragmented tools usage and errors" {
    const input =
        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think\",\"content\":\"hel\",\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"pa\"}}]}}]}\n\n" ++
        "data: {\"choices\":[{\"delta\":{\"content\":\"lo\",\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"th\\\":\\\"a\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n" ++
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":4},\"error\":{\"message\":\"nested detail\"}}\n\n" ++
        "data: [DONE]\n\n";
    var reader = std.Io.Reader.fixed(input);
    var cancel = std.atomic.Value(bool).init(false);
    const Capture = struct {
        text: std.ArrayList(u8) = .empty,
        reasoning: std.ArrayList(u8) = .empty,
        fn textChunk(raw: *anyopaque, chunk: []const u8) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.text.appendSlice(std.testing.allocator, chunk) catch unreachable;
        }
        fn reasoningChunk(raw: *anyopaque, chunk: []const u8) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.reasoning.appendSlice(std.testing.allocator, chunk) catch unreachable;
        }
    };
    var capture: Capture = .{};
    defer capture.text.deinit(std.testing.allocator);
    defer capture.reasoning.deinit(std.testing.allocator);
    const completion = try consume(std.testing.allocator, &reader, &capture, Capture.textChunk, null, Capture.reasoningChunk, null, &cancel, null);
    defer {
        if (completion.content) |value| std.testing.allocator.free(@constCast(value));
        types.freeToolCallSlice(std.testing.allocator, @constCast(completion.tool_calls));
        if (completion.provider_failure_detail) |value| std.testing.allocator.free(@constCast(value));
    }
    try std.testing.expectEqualStrings("hello", completion.content.?);
    try std.testing.expectEqualStrings("think", capture.reasoning.items);
    try std.testing.expectEqualStrings("{\"path\":\"a\"}", completion.tool_calls[0].arguments_json);
    try std.testing.expectEqual(types.ProviderFinishReason.provider_error, completion.finish_reason.?);
    try std.testing.expectEqual(@as(?u64, 12), completion.usage.input_tokens);
    try std.testing.expectEqualStrings("nested detail", completion.provider_failure_detail.?);
}

test "OpenAI SSE error is authoritative before or after finish" {
    const cases = [_][]const u8{
        "data: {\"error\":{\"message\":\"failed first\"}}\n\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: {\"error\":{\"message\":\"failed last\"}}\n\ndata: [DONE]\n\n",
    };
    const Capture = struct {
        fn discard(_: *anyopaque, _: []const u8) void {}
    };
    var callback_ctx: u8 = 0;
    for (cases) |input| {
        var reader = std.Io.Reader.fixed(input);
        var cancel = std.atomic.Value(bool).init(false);
        const completion = try consume(std.testing.allocator, &reader, &callback_ctx, Capture.discard, null, null, null, &cancel, null);
        defer {
            if (completion.content) |value| std.testing.allocator.free(@constCast(value));
            types.freeToolCallSlice(std.testing.allocator, @constCast(completion.tool_calls));
            if (completion.provider_failure_detail) |value| std.testing.allocator.free(@constCast(value));
        }
        try std.testing.expectEqual(types.ProviderFinishReason.provider_error, completion.finish_reason.?);
    }
}

test "OpenAI SSE rejects sparse tool indexes" {
    const input = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":64,\"id\":\"call\",\"function\":{\"name\":\"run\",\"arguments\":\"{}\"}}]}}]}\n\n";
    var reader = std.Io.Reader.fixed(input);
    var cancel = std.atomic.Value(bool).init(false);
    var callback_ctx: u8 = 0;
    const Capture = struct {
        fn discard(_: *anyopaque, _: []const u8) void {}
    };
    try std.testing.expectError(
        error.OpenAiToolIndexTooLarge,
        consume(std.testing.allocator, &reader, &callback_ctx, Capture.discard, null, null, null, &cancel, null),
    );
}

test "OpenAI SSE bounds retained content and tool accumulation" {
    const alloc = std.testing.allocator;
    const oversized = try alloc.alloc(u8, max_tool_arguments_bytes + 1);
    defer alloc.free(oversized);
    @memset(oversized, 'x');
    var arguments: std.ArrayList(u8) = .empty;
    defer arguments.deinit(alloc);
    var total: usize = 0;
    try std.testing.expectError(error.OpenAiToolArgumentsTooLarge, appendToolArguments(alloc, &arguments, oversized, &total));

    var content: std.ArrayList(u8) = .empty;
    defer content.deinit(alloc);
    try retainContent(alloc, &content, oversized, 1024);
    try std.testing.expectEqual(@as(usize, 1024), content.items.len);
}

test "OpenAI SSE buffers final tool identity before argument callbacks" {
    const input =
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_\",\"function\":{\"name\":\"read_\",\"arguments\":\"{\\\"path\\\":\"}}]}}]}\n\n" ++
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"file\",\"arguments\":\"\\\"a\\\"}\"}}]}}]}\n\n" ++
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"read_file\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n" ++
        "data: [DONE]\n\n";
    const Capture = struct {
        order: std.ArrayList(u8) = .empty,
        id: std.ArrayList(u8) = .empty,
        name: std.ArrayList(u8) = .empty,
        arguments: std.ArrayList(u8) = .empty,

        fn content(_: *anyopaque, _: []const u8) void {}
        fn start(raw: *anyopaque, id: []const u8, name: []const u8, _: ?[]const u8) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.order.append(std.testing.allocator, 'S') catch unreachable;
            self.id.appendSlice(std.testing.allocator, id) catch unreachable;
            self.name.appendSlice(std.testing.allocator, name) catch unreachable;
        }
        fn argumentsChunk(raw: *anyopaque, chunk: []const u8) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.order.append(std.testing.allocator, 'A') catch unreachable;
            self.arguments.appendSlice(std.testing.allocator, chunk) catch unreachable;
        }
        fn deinit(self: *@This()) void {
            self.order.deinit(std.testing.allocator);
            self.id.deinit(std.testing.allocator);
            self.name.deinit(std.testing.allocator);
            self.arguments.deinit(std.testing.allocator);
        }
    };
    var capture: Capture = .{};
    defer capture.deinit();
    var reader = std.Io.Reader.fixed(input);
    var cancel = std.atomic.Value(bool).init(false);
    const completion = try consume(std.testing.allocator, &reader, &capture, Capture.content, Capture.start, null, Capture.argumentsChunk, &cancel, null);
    defer types.freeToolCallSlice(std.testing.allocator, @constCast(completion.tool_calls));
    try std.testing.expectEqualStrings("SA", capture.order.items);
    try std.testing.expectEqualStrings("call_1", capture.id.items);
    try std.testing.expectEqualStrings("read_file", capture.name.items);
    try std.testing.expectEqualStrings("{\"path\":\"a\"}", capture.arguments.items);
}
