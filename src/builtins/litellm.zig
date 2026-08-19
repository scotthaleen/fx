const std = @import("std");
const stream_provider = @import("../core/agent/stream_provider.zig");
const oauth_transport = @import("../core/auth/oauth_transport.zig");
const secret = @import("../core/auth/secret.zig");
const gateway_provider = @import("../core/gateway/gateway_provider.zig");
const model_catalog = @import("../core/gateway/model_catalog.zig");
const openai_json = @import("../core/openai/openai_json.zig");
const output_contracts = @import("../core/output/output_contracts.zig");
const io_mod = @import("../core/shared/io.zig");
const generation_usage = @import("../core/session/generation_usage_provider.zig");
const web_search_contract = @import("../core/tooling/web_search_contract.zig");
const web_search_provider = @import("../core/tooling/web_search_provider.zig");
const gateway_client = @import("../gateway/client.zig");

const Allocator = std.mem.Allocator;
const models_response_max_bytes: usize = 4 * 1024 * 1024;

pub const agent_stream_provider = stream_provider.Provider{
    .build_fn = buildRequest,
    .stream_fn = streamCompletion,
};

pub const provider = gateway_provider.Provider{
    .agent_stream = agent_stream_provider,
    .oauth_transport = oauth_transport.unavailable_provider,
    .chat_url = .{ .resolve_fn = resolveChatUrl },
    .cli_model_catalog = .{ .fetch_fn = fetchCliModels },
    .credits = .{ .fetch_fn = unavailableCredits },
    .generation_usage = generation_usage.unavailable_provider,
    .web_search = .{
        .policy = .{},
        .preferred_backends_fn = noWebSearchBackends,
        .execute_fn = unavailableWebSearch,
    },
    .model_catalog = .{ .fetch_fn = fetchModels },
};

fn buildRequest(_: ?*anyopaque, alloc: Allocator, request: stream_provider.BuildRequest) anyerror![]u8 {
    return openai_json.buildRequest(alloc, request);
}

fn streamCompletion(_: ?*anyopaque, alloc: Allocator, request: stream_provider.Request) anyerror!stream_provider.Result {
    const result = gateway_client.streamOpenAiCompletion(alloc, .{
        .api_key = request.api_key,
        .model = request.model,
        .retry_count = request.retry_count,
        .chat_url = request.chat_url,
        .payload = request.payload,
        .trace_ctx = request.trace_ctx,
        .content_capture_limit = request.content_capture_limit,
        .delivery = request.delivery,
        .on_reasoning_chunk = request.on_reasoning_chunk,
        .on_tool_input_chunk = request.on_tool_input_chunk,
        .provider_attempt_owner = switch (request.provider_attempt_owner) {
            .transport => .transport,
            .agent => .agent,
        },
    }, request.callback_ctx, request.on_content_chunk, request.on_tool_start, request.cancel_flag) catch |err| {
        request.attempt_evidence.network_failure = gateway_client.networkFailureEvidence(err, request.delivery.load());
        return err;
    };
    return .{
        .status = result.status,
        .completion = result.completion,
        .err_body = result.err_body,
        .retry_after_seconds = result.retry_after_seconds,
        .ownership = .owned,
    };
}

fn resolveChatUrl(_: ?*anyopaque, fallback: []const u8) []const u8 {
    return fallback;
}

fn fetchModels(_: ?*anyopaque, alloc: Allocator, input: model_catalog.FetchInput) Allocator.Error!model_catalog.ProviderResult {
    if (input.cancel_flag) |flag| if (flag.load(.seq_cst)) return .{ .failure = .{ .category = .cancellation } };
    const key = io_mod.getenv("LITELLM_API_KEY") orelse return .{ .failure = .{ .category = .authentication } };
    var result = fetchModelsJson(alloc, input.endpoint, key) catch return .{ .failure = .{ .category = .transport } };
    defer result.body.deinit(alloc);
    if (result.status != .ok) return .{ .failure = model_catalog.failureForHttpStatus(result.status) };
    return parseModels(alloc, result.body.items) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return .{ .failure = .{ .category = .malformed_response } },
    };
}

const ModelsResponse = struct {
    status: std.http.Status,
    body: std.ArrayList(u8),
};

fn fetchModelsJson(alloc: Allocator, url: []const u8, key: []const u8) !ModelsResponse {
    var client: std.http.Client = .{ .allocator = alloc, .io = io_mod.getIo() };
    defer client.deinit();
    const auth = try std.fmt.allocPrint(alloc, "Bearer {s}", .{key});
    defer secret.zeroAndFree(alloc, auth);
    const uri = try std.Uri.parse(url);
    var request = try client.request(.GET, uri, .{
        .headers = .{
            .authorization = .{ .override = auth },
            .accept_encoding = .omit,
            .user_agent = .{ .override = gateway_client.user_agent },
        },
        .extra_headers = &.{.{ .name = "Accept", .value = "application/json" }},
        .redirect_behavior = .unhandled,
    });
    defer request.deinit();
    try request.sendBodiless();
    if (request.connection) |connection| try connection.flush();
    var response = try request.receiveHead(&.{});
    var transfer_buffer: [16 * 1024]u8 = undefined;
    const body_reader = response.reader(&transfer_buffer);
    const bytes = try body_reader.allocRemaining(alloc, .limited(models_response_max_bytes));
    var body: std.ArrayList(u8) = .empty;
    body.items = bytes;
    body.capacity = bytes.len;
    return .{ .status = response.head.status, .body = body };
}

fn parseModels(alloc: Allocator, body: []const u8) !model_catalog.ProviderResult {
    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, body, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidLiteLlmModels;
    const data = parsed.value.object.get("data") orelse return error.InvalidLiteLlmModels;
    if (data != .array) return error.InvalidLiteLlmModels;
    var entries: std.ArrayList(model_catalog.ModelCatalogEntry) = .empty;
    errdefer model_catalog.freeModelCatalog(alloc, &entries);
    for (data.array.items) |item| {
        if (item != .object) continue;
        const id = item.object.get("id") orelse continue;
        if (id != .string or id.string.len == 0) continue;
        const owned_id = try alloc.dupe(u8, id.string);
        errdefer alloc.free(owned_id);
        const model_type = try alloc.dupe(u8, "language");
        errdefer alloc.free(model_type);
        try entries.append(alloc, .{
            .id = owned_id,
            .model_type = model_type,
        });
    }
    return .{ .catalog = entries };
}

fn fetchCliModels(_: ?*anyopaque, alloc: Allocator, input: gateway_provider.CliModelCatalogInput) gateway_provider.CliModelCatalogResult {
    const result = fetchModels(null, alloc, .{ .access = input.access, .endpoint = input.endpoint, .cancel_flag = input.cancel_flag }) catch {
        return .{ .failure = .{ .access = .init(input.access), .anonymous_fallback_used = false, .failure = .{ .category = .resource_exhausted } } };
    };
    return switch (result) {
        .failure => |failure| .{ .failure = .{ .access = .init(input.access), .anonymous_fallback_used = false, .failure = failure } },
        .catalog => |catalog| blk: {
            var owned = catalog;
            defer model_catalog.freeModelCatalog(alloc, &owned);
            const ids = model_catalog.projectModelIds(alloc, owned.items) catch return .{ .failure = .{ .access = .init(input.access), .anonymous_fallback_used = false, .failure = .{ .category = .resource_exhausted } } };
            break :blk .{ .loaded = .{ .ids = ids, .provenance = .{ .access = .init(input.access) } } };
        },
    };
}

fn unavailableCredits(_: ?*anyopaque, _: Allocator, _: gateway_provider.CreditsLookupInput) output_contracts.CreditsSnapshot {
    return .{ .err_message = "credits are unavailable for LiteLLM" };
}

fn noWebSearchBackends(_: ?*anyopaque) anyerror!?[]const web_search_contract.SearchBackendId {
    return null;
}

fn unavailableWebSearch(_: ?*anyopaque, _: Allocator, _: web_search_provider.Inputs, _: web_search_contract.ProviderRequest, _: ?web_search_contract.ProgressFn, _: ?*anyopaque) anyerror!web_search_contract.ProviderResponse {
    return error.WebSearchProviderUnavailable;
}

test "LiteLLM model parser accepts OpenAI data ids" {
    var result = try parseModels(std.testing.allocator, "{\"data\":[{\"id\":\"local/model\"}]}");
    defer switch (result) {
        .catalog => |*catalog| model_catalog.freeModelCatalog(std.testing.allocator, catalog),
        .failure => {},
    };
    try std.testing.expectEqual(@as(usize, 1), result.catalog.items.len);
    try std.testing.expectEqualStrings("local/model", result.catalog.items[0].id);
    try std.testing.expect(!result.catalog.items[0].has_tool_use);
}
