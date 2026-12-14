.PHONY: all build test debug clean
all: build
build:
	cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
	cmake --build build --parallel 2 --config Release
test: build
	cd build && ctest -C Release --output-on-failure
debug:
	cmake -S . -B build-debug -DCMAKE_BUILD_TYPE=Debug
	cmake --build build-debug --parallel 2 --config Debug
	cd build-debug && ctest -C Debug --output-on-failure
clean:
	cmake -E remove_directory build
	cmake -E remove_directory build-debug
