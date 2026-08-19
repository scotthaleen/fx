const std = @import("std");

pub const Kind = enum {
    vercel,
    litellm,
};

pub const Selection = struct {
    kind: Kind,
    base_url: ?[]const u8 = null,
    api_key: ?[]const u8 = null,
};

pub const ResolveError = error{
    UnknownProvider,
    MissingLiteLlmBaseUrl,
    MissingLiteLlmApiKey,
    MissingLiteLlmModel,
    InvalidLiteLlmBaseUrl,
};

pub fn kind(provider: ?[]const u8) error{UnknownProvider}!Kind {
    const name = provider orelse return .vercel;
    if (std.mem.eql(u8, name, "vercel")) return .vercel;
    if (std.mem.eql(u8, name, "litellm")) return .litellm;
    return error.UnknownProvider;
}

pub fn resolve(provider: ?[]const u8, base_url: ?[]const u8, api_key: ?[]const u8, model: ?[]const u8) ResolveError!Selection {
    const selected_kind = try kind(provider);
    if (selected_kind == .vercel) return .{ .kind = .vercel };

    const base = base_url orelse return error.MissingLiteLlmBaseUrl;
    if (!validBaseUrl(base)) return error.InvalidLiteLlmBaseUrl;
    const key = api_key orelse return error.MissingLiteLlmApiKey;
    if (key.len == 0) return error.MissingLiteLlmApiKey;
    const selected_model = model orelse return error.MissingLiteLlmModel;
    if (selected_model.len == 0) return error.MissingLiteLlmModel;
    return .{ .kind = .litellm, .base_url = base, .api_key = key };
}

pub fn normalizedEndpoint(alloc: std.mem.Allocator, base_url: []const u8, suffix: []const u8) ![]u8 {
    const base = std.mem.trimEnd(u8, base_url, "/");
    if (std.mem.endsWith(u8, base, suffix)) return alloc.dupe(u8, base);
    return std.fmt.allocPrint(alloc, "{s}{s}", .{ base, suffix });
}

pub fn supportsNativeInvocation(args: []const [:0]const u8) bool {
    const command_index = nativeCommandIndex(args) orelse return false;
    return std.mem.eql(u8, args[command_index], "ask");
}

pub fn isNativeHelpInvocation(args: []const [:0]const u8) bool {
    const command_index = nativeCommandIndex(args) orelse return false;
    if (!std.mem.eql(u8, args[command_index], "ask") or command_index + 2 != args.len) return false;
    const flag = args[command_index + 1];
    return std.mem.eql(u8, flag, "--help") or std.mem.eql(u8, flag, "-h");
}

fn nativeCommandIndex(args: []const [:0]const u8) ?usize {
    var index: usize = 0;
    while (index < args.len) : (index += 1) {
        const arg = args[index];
        if (std.mem.eql(u8, arg, "--context-limit") or std.mem.eql(u8, arg, "--add-dir")) {
            index += 1;
            continue;
        }
        if (std.mem.startsWith(u8, arg, "--context-limit=") or
            std.mem.startsWith(u8, arg, "--add-dir=") or
            std.mem.eql(u8, arg, "--no-additional-dirs")) continue;
        return index;
    }
    return null;
}

fn validBaseUrl(url: []const u8) bool {
    const uri = std.Uri.parse(url) catch return false;
    if (uri.user != null or uri.password != null or uri.query != null or uri.fragment != null) return false;
    const host = uri.host orelse return false;
    const scheme = uri.scheme;
    if (std.mem.eql(u8, scheme, "https")) return true;
    if (!std.mem.eql(u8, scheme, "http")) return false;
    const value = host.percent_encoded;
    return std.mem.eql(u8, value, "localhost") or
        std.mem.eql(u8, value, "127.0.0.1") or
        std.mem.eql(u8, value, "[::1]") or
        std.mem.eql(u8, value, "::1");
}

test "provider selection defaults to Vercel and fails closed" {
    try std.testing.expectEqual(Kind.vercel, (try resolve(null, null, null, null)).kind);
    try std.testing.expectEqual(Kind.vercel, (try resolve("vercel", null, null, null)).kind);
    try std.testing.expectError(error.UnknownProvider, resolve("other", null, null, null));
}

test "LiteLLM selection validates credentials and trusted base URLs" {
    try std.testing.expectError(error.MissingLiteLlmBaseUrl, resolve("litellm", null, "key", "model"));
    try std.testing.expectError(error.MissingLiteLlmApiKey, resolve("litellm", "https://proxy.test/v1", null, "model"));
    try std.testing.expectError(error.MissingLiteLlmModel, resolve("litellm", "https://proxy.test/v1", "key", null));
    try std.testing.expectError(error.InvalidLiteLlmBaseUrl, resolve("litellm", "http://proxy.test/v1", "key", "model"));
    try std.testing.expectError(error.InvalidLiteLlmBaseUrl, resolve("litellm", "https://user@proxy.test/v1", "key", "model"));
    try std.testing.expectError(error.InvalidLiteLlmBaseUrl, resolve("litellm", "https://proxy.test/v1?tenant=a", "key", "model"));
    try std.testing.expectError(error.InvalidLiteLlmBaseUrl, resolve("litellm", "https://proxy.test/v1#fragment", "key", "model"));
    try std.testing.expectEqual(Kind.litellm, (try resolve("litellm", "https://proxy.test/v1", "key", "model")).kind);
    try std.testing.expectEqual(Kind.litellm, (try resolve("litellm", "http://127.0.0.1:4000/v1", "key", "model")).kind);
}

test "LiteLLM endpoint normalization avoids duplicate suffixes" {
    const alloc = std.testing.allocator;
    const appended = try normalizedEndpoint(alloc, "https://proxy.test/v1/", "/chat/completions");
    defer alloc.free(appended);
    try std.testing.expectEqualStrings("https://proxy.test/v1/chat/completions", appended);

    const unchanged = try normalizedEndpoint(alloc, appended, "/chat/completions");
    defer alloc.free(unchanged);
    try std.testing.expectEqualStrings(appended, unchanged);
}

test "LiteLLM native invocation scope accepts ask after workspace modifiers only" {
    try std.testing.expect(supportsNativeInvocation(&.{"ask"}));
    try std.testing.expect(supportsNativeInvocation(&.{ "--add-dir", "../other", "ask" }));
    try std.testing.expect(!supportsNativeInvocation(&.{}));
    try std.testing.expect(!supportsNativeInvocation(&.{ "status", "ask" }));
}

test "provider kind can validate command scope before LiteLLM configuration" {
    try std.testing.expectEqual(Kind.litellm, try kind("litellm"));
    try std.testing.expect(!supportsNativeInvocation(&.{"status"}));
    try std.testing.expectError(error.UnknownProvider, kind("other"));
}

test "LiteLLM ask help is identifiable before provider configuration" {
    try std.testing.expect(isNativeHelpInvocation(&.{ "ask", "--help" }));
    try std.testing.expect(isNativeHelpInvocation(&.{ "--add-dir=../other", "ask", "-h" }));
    try std.testing.expect(!isNativeHelpInvocation(&.{"ask"}));
    try std.testing.expect(!isNativeHelpInvocation(&.{ "status", "--help" }));
}
