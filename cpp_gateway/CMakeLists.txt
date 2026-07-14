cmake_minimum_required(VERSION 3.20)
project(SaraswatiGateway LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(saraswati_gateway src/main.cpp)
target_compile_options(saraswati_gateway PRIVATE -Wall -Wextra -O2)
