"""Guest-side C ABI table without host, platform or ECS dependencies."""
comptime FLINT_PLUGIN_API_VERSION: UInt32 = 2
comptime FLINT_PLUGIN_API_V2_MAGIC: UInt32 = 0x32415046  # "FPA2"

# Host C-ABI vtable function pointer types
comptime ApiSpawnEmptyFn = def(Int) thin abi("C") -> UInt64
comptime ApiDespawnFn = def(Int, UInt64) thin abi("C") -> Int32
comptime ApiIsAliveFn = def(Int, UInt64) thin abi("C") -> Int32
comptime ApiEntityCountFn = def(Int) thin abi("C") -> Int
comptime ApiRegisterCompFn = def(Int, UInt64, Int, Int, Int) thin abi("C") -> Int
comptime ApiInsertCompFn = def(Int, UInt64, Int, Int) thin abi("C") -> Int32
comptime ApiGetCompMutFn = def(Int, UInt64, Int) thin abi("C") -> Int
comptime ApiGuestRowCb = def(UInt64, Int, Float32) thin abi("C") -> None
comptime ApiForEach1Fn = def(Int, Int, ApiGuestRowCb, Float32) thin abi("C") -> Int
comptime ApiUpsertResFn = def(Int, UInt64, Int, Int) thin abi("C") -> Int
comptime ApiGetResFn = def(Int, UInt64) thin abi("C") -> Int
comptime ApiGetCompFn = def(Int, UInt64, Int) thin abi("C") -> Int
comptime ApiHasCompFn = def(Int, UInt64, Int) thin abi("C") -> Int32
comptime ApiRemoveCompFn = def(Int, UInt64, Int) thin abi("C") -> Int32
comptime ApiRegisterPodSchemaFn = def(Int, Int, Int, Int) thin abi("C") -> Int


@fieldwise_init
struct PluginApiViewV2(Copyable, ImplicitlyCopyable, Movable):
    """Validated C-ABI v2 host table passed to hot-reloadable `.so` gameplay plugins."""
    var magic: UInt32
    var version: UInt32
    var struct_size: UInt64
    var spawn_empty: ApiSpawnEmptyFn
    var despawn: ApiDespawnFn
    var is_alive: ApiIsAliveFn
    var entity_count: ApiEntityCountFn
    var register_pod_component: ApiRegisterCompFn
    var insert_raw_pod: ApiInsertCompFn
    var get_raw_ptr_mut: ApiGetCompMutFn
    var for_each_pod1: ApiForEach1Fn
    var upsert_pod_resource: ApiUpsertResFn
    var get_resource_ptr: ApiGetResFn
    var get_raw_ptr: ApiGetCompFn
    var has_component: ApiHasCompFn
    var remove_component: ApiRemoveCompFn
    var register_pod_schema: ApiRegisterPodSchemaFn
