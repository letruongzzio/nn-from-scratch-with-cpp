cmake_minimum_required(VERSION 3.16)
project(nn_cpp LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Add new implementation files here as the team creates them.
add_library(nn STATIC
    src/activations/relu.cpp
    src/activations/sigmoid.cpp
    src/activations/tanh.cpp
    src/core/initializers.cpp
    src/core/operations.cpp
    src/core/parameter.cpp
    src/core/tensor.cpp
    src/data/dataloader.cpp
    src/data/in_memory_dataset.cpp
    src/layers/dense.cpp
    src/losses/cross_entropy.cpp
    src/losses/mse.cpp
    src/models/sequential.cpp
    src/optimizers/optimizer.cpp
    src/optimizers/sgd.cpp
    src/training/metrics.cpp
    src/training/trainer.cpp
)
target_include_directories(nn PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(MSVC)
    target_compile_options(nn PRIVATE /W4)
else()
    target_compile_options(nn PRIVATE -Wall -Wextra -Wpedantic)
endif()

enable_testing()
# Register another test by adding the same three lines with its own name.
add_executable(test_tensor tests/test_tensor.cpp)
target_link_libraries(test_tensor PRIVATE nn)
add_test(NAME test_tensor COMMAND test_tensor)
<<<<<<< Updated upstream
=======

add_executable(test_mse tests/test_mse.cpp)
target_link_libraries(test_mse PRIVATE nn)
add_test(NAME test_mse COMMAND test_mse)

add_executable(test_cross_entropy tests/test_cross_entropy.cpp)
target_link_libraries(test_cross_entropy PRIVATE nn)
add_test(NAME test_cross_entropy COMMAND test_cross_Entropy)
>>>>>>> Stashed changes
