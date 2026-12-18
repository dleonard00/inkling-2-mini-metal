CXX      = clang++
OBJCXX   = clang++

CXXFLAGS    = -O3 -std=c++20 -arch arm64 -DACCELERATE_NEW_LAPACK -I native -I src
OBJCXXFLAGS = -O3 -std=c++20 -fobjc-arc -arch arm64 -I native
LDFLAGS     = -lpthread -framework Metal -framework Foundation -framework Accelerate

all: build/libinkling2_mini_metal.dylib build/inkling2-mini-test
dylib: build/libinkling2_mini_metal.dylib

build:
	mkdir -p build

build/metal_bridge.o: native/metal_bridge.mm native/metal_bridge.h | build
	$(OBJCXX) $(OBJCXXFLAGS) -fPIC -c native/metal_bridge.mm -o $@

build/c_api.o: src/c_api.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) $(CXXFLAGS) -fPIC -c src/c_api.cpp -o $@

build/libinkling2_mini_metal.dylib: build/c_api.o build/metal_bridge.o
	$(CXX) $(CXXFLAGS) -shared $^ $(LDFLAGS) -o $@

build/test_main.o: src/test_main.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) $(CXXFLAGS) -c src/test_main.cpp -o $@

build/inkling2-mini-test: build/test_main.o build/metal_bridge.o
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

clean:
	rm -rf build
