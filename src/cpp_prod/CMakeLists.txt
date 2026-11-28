cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

project(moj_projekt_torch LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT MSVC)
    message(FATAL_ERROR
        "Ten pakiet libtorch wymaga kompilatora MSVC (cl.exe). "
        "Obecnie używany jest kompilator MinGW. W CLion utwórz Toolchain "
        "Visual Studio i ponownie skonfiguruj/wyczyść projekt.")
endif()

set(Torch_ROOT_DEFAULT "C:/LibTorch/libtorch" CACHE PATH "Root directory of libtorch")
if(NOT Torch_DIR)
    list(PREPEND CMAKE_PREFIX_PATH "${Torch_ROOT_DEFAULT}")
endif()

find_package(Torch REQUIRED)

add_executable(moj_program main.cpp)
target_compile_features(moj_program PRIVATE cxx_std_17)
target_compile_options(moj_program PRIVATE ${TORCH_CXX_FLAGS})
target_link_libraries(moj_program PRIVATE "${TORCH_LIBRARIES}")

if(MSVC)
    file(GLOB TORCH_DLLS CONFIGURE_DEPENDS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
    add_custom_command(TARGET moj_program POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        ${TORCH_DLLS}
        "$<TARGET_FILE_DIR:moj_program>"
        COMMENT "Copying libtorch DLLs next to moj_program.exe"
    )
endif()
