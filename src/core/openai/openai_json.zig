const std = @import("std");
const stream_provider = @import("../agent/stream_provider.zig");
const types = @import("../shared/types.zig");

const Allocator = std.mem.Allocator;

pub fn buildRequest(alloc: Allocator, request: stream_provider.BuildRequest) ![]u8 {
    if (request.verified_images != null or request.response_format != null or request.vision_mode == .required) {
        return error.UnsupportedLiteLlmRequestFeature;
    }
    if (request.budget) |budget| {
        if (budget.cancel_flag) |flag| if (flag.load(.seq_cst)) return error.Cancelled;
    }

    var out: std.Io.Writer.Allocating = .init(alloc);
    errdefer out.deinit();
    try out.writer.writeAll("{\"model\":");
    try std.json.Stringify.value(request.model, .{}, &out.writer);
    try out.writer.writeAll(",\"stream\":true,\"stream_options\":{\"include_usage\":true},\"messages\":[");
    for (request.messages, 0..) |message, index| {
        if (index > 0) try out.writer.writeByte(',');
        try writeMessage(&out.writer, message);
    }
    try out.writer.writeByte(']');
    if (request.tool_choice == .auto) {
        try out.writer.writeAll(",\"tools\":[");
        var tool_count: usize = 0;
        try writeTools(alloc, &out.writer, request.serialized_tools, &tool_count);
        for (request.selected_dynamic_tool_schemas) |schema| {
            var parsed = try std.json.parseFromSlice(std.json.Value, alloc, schema, .{});
            defer parsed.deinit();
            try writeTool(&out.writer, parsed.value, &tool_count);
        }
        try out.writer.writeByte(']');
    }
    if (request.max_output_tokens) |limit| try out.writer.print(",\"max_completion_tokens\":{d}", .{limit});
    if (request.provider_options.parallel_tool_calls) |parallel| {
        try out.writer.writeAll(",\"parallel_tool_calls\":");
        try out.writer.writeAll(if (parallel) "true" else "false");
    }
    try out.writer.writeByte('}');
    return out.toOwnedSlice();
}

fn writeMessage(writer: *std.Io.Writer, message: types.ChatMessage) !void {
    try writer.writeAll("{\"role\":");
    try std.json.Stringify.value(@tagName(message.role), .{}, writer);
    if (message.content) |content| {
        try writer.writeAll(",\"content\":");
        try std.json.Stringify.value(content, .{}, writer);
    } else if (message.role == .assistant) {
        try writer.writeAll(",\"content\":null");
    }
    if (message.role == .assistant and message.tool_calls.len > 0) {
        try writer.writeAll(",\"tool_calls\":[");
        for (message.tool_calls, 0..) |call, index| {
            if (index > 0) try writer.writeByte(',');
            try writer.writeAll("{\"id\":");
            try std.json.Stringify.value(call.id, .{}, writer);
            try writer.writeAll(",\"type\":\"function\",\"function\":{\"name\":");
            try std.json.Stringify.value(call.name, .{}, writer);
            try writer.writeAll(",\"arguments\":");
            try std.json.Stringify.value(call.arguments_json, .{}, writer);
            try writer.writeAll("}}");
        }
        try writer.writeByte(']');
    }
    if (message.role == .tool) {
        const call_id = message.tool_call_id orelse return error.InvalidLiteLlmHistory;
        try writer.writeAll(",\"tool_call_id\":");
        try std.json.Stringify.value(call_id, .{}, writer);
    }
    try writer.writeByte('}');
}

fn writeTools(alloc: Allocator, writer: *std.Io.Writer, json: []const u8, count: *usize) !void {
    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, json, .{});
    defer parsed.deinit();
    if (parsed.value != .array) return error.InvalidLiteLlmTools;
    for (parsed.value.array.items) |tool| {
        try writeTool(writer, tool, count);
    }
}

fn writeTool(writer: *std.Io.Writer, tool: std.json.Value, count: *usize) !void {
    if (tool != .object) return error.InvalidLiteLlmTools;
    const tool_type = tool.object.get("type") orelse return error.InvalidLiteLlmTools;
    if (tool_type != .string) return error.InvalidLiteLlmTools;
    if (!std.mem.eql(u8, tool_type.string, "function")) return;
    const name = tool.object.get("name") orelse return error.InvalidLiteLlmTools;
    const description = tool.object.get("description") orelse return error.InvalidLiteLlmTools;
    const schema = tool.object.get("inputSchema") orelse return error.InvalidLiteLlmTools;
    if (name != .string or description != .string) return error.InvalidLiteLlmTools;
    if (count.* > 0) try writer.writeByte(',');
    count.* += 1;
    try writer.writeAll("{\"type\":\"function\",\"function\":{\"name\":");
    try std.json.Stringify.value(name.string, .{}, writer);
    try writer.writeAll(",\"description\":");
    try std.json.Stringify.value(description.string, .{}, writer);
    try writer.writeAll(",\"parameters\":");
    try std.json.Stringify.value(schema, .{}, writer);
    try writer.writeAll("}}");
}

test "OpenAI request maps messages tools choice and output limit" {
    const calls = [_]types.ToolCall{.{ .id = "call_1", .name = "read_file", .arguments_json = "{\"path\":\"a\"}" }};
    const messages = [_]types.ChatMessage{
        .{ .role = .system, .content = "rules" },
        .{ .role = .user, .content = "read it" },
        .{ .role = .assistant, .tool_calls = &calls },
        .{ .role = .tool, .content = "contents", .tool_call_id = "call_1", .tool_name = "read_file" },
    };
    const body = try buildRequest(std.testing.allocator, .{
        .model = "local/model",
        .serialized_tools = "[{\"type\":\"function\",\"name\":\"read_file\",\"description\":\"Read\",\"inputSchema\":{\"type\":\"object\"}}]",
        .messages = &messages,
        .tool_choice = .auto,
        .provider_options = .{},
        .max_output_tokens = 4096,
    });
    defer std.testing.allocator.free(body);
    try std.testing.expect(std.mem.find(u8, body, "\"stream_options\":{\"include_usage\":true}") != null);
    try std.testing.expect(std.mem.find(u8, body, "\"function\":{\"name\":\"read_file\"") != null);
    try std.testing.expect(std.mem.find(u8, body, "\"tool_call_id\":\"call_1\"") != null);
    try std.testing.expect(std.mem.find(u8, body, "\"max_completion_tokens\":4096") != null);
    try std.testing.expect(std.mem.find(u8, body, "\"tool_choice\"") == null);
}

test "OpenAI request omits tools when tool choice is none" {
    const messages = [_]types.ChatMessage{.{ .role = .user, .content = "continue" }};
    const body = try buildRequest(std.testing.allocator, .{
        .model = "local/model",
        .serialized_tools = "[{\"type\":\"function\",\"name\":\"read_file\",\"description\":\"Read\",\"inputSchema\":{\"type\":\"object\"}}]",
        .messages = &messages,
        .tool_choice = .none,
        .provider_options = .{},
    });
    defer std.testing.allocator.free(body);
    try std.testing.expect(std.mem.find(u8, body, "\"tools\"") == null);
    try std.testing.expect(std.mem.find(u8, body, "\"tool_choice\"") == null);
}
