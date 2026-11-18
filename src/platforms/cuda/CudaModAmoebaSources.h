#pragma once

#include <string>

namespace Modify {

// ModAmoeba 全部设备端 kernel 源码，需拼接在 GetCudaModifyCommonSource() 之后
auto GetCudaModAmoebaSource() -> std::string;

} // namespace Modify
