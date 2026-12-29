cmake_minimum_required(VERSION 3.24)
project(qwen_go_brrr LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

add_executable(metal_probe src/metal_probe.mm)
target_compile_options(metal_probe PRIVATE -O3 -fobjc-arc -Wall -Wextra)
target_link_libraries(metal_probe PRIVATE
    "-framework Metal"
    "-framework Foundation"
)

add_executable(kernel_bench src/kernel_bench.mm)
target_compile_options(kernel_bench PRIVATE -O3 -fobjc-arc -Wall -Wextra)
target_link_libraries(kernel_bench PRIVATE
    "-framework Metal"
    "-framework Foundation"
)
