cmake_minimum_required(VERSION 3.27)
project(confer_gpu LANGUAGES CXX CUDA)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(CUDAToolkit REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
find_package(nlohmann_json REQUIRED)

set(class_table "${CMAKE_CURRENT_BINARY_DIR}/gbpe_class_table.h")
add_custom_command(
    OUTPUT "${class_table}"
    COMMAND Python::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_class_table.py" "${class_table}"
    DEPENDS tools/gen_class_table.py
    COMMENT "Generating and verifying Unicode classification tables"
    VERBATIM
)

pybind11_add_module(_native NO_EXTRAS
    src/bindings.cc
    src/device_vocab.cc
    src/nfc.cu
    src/tokenizer.cu
    src/vocab.cc
    "${class_table}"
)
set_target_properties(_native PROPERTIES CUDA_ARCHITECTURES 90)
target_compile_features(_native PRIVATE cxx_std_17 cuda_std_20)
target_include_directories(_native PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(_native PRIVATE CUDA::cudart nlohmann_json::nlohmann_json)
target_compile_options(_native PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --extended-lambda>
)

install(TARGETS _native LIBRARY DESTINATION confer_gpu)

add_library(json_grammar OBJECT src/json.cu)
target_compile_features(json_grammar PRIVATE cuda_std_17)
set_target_properties(json_grammar PROPERTIES CUDA_ARCHITECTURES 90-real CUDA_CUBIN_COMPILATION ON)
install(FILES $<TARGET_OBJECTS:json_grammar> DESTINATION confer_gpu RENAME json.cubin)
