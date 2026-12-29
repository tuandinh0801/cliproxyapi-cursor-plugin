GO ?= go
GOOS := $(shell $(GO) env GOOS)
PLUGIN_ID := spx-cursor
DIST_DIR := dist
LINUX_LIB := $(DIST_DIR)/$(PLUGIN_ID)-linux-amd64.so
EXT := so
ifeq ($(GOOS),darwin)
EXT := dylib
endif
ifeq ($(GOOS),windows)
EXT := dll
endif

.PHONY: build build-linux-amd64 test clean
build:
	mkdir -p $(DIST_DIR)
	CGO_ENABLED=1 $(GO) build -buildmode=c-shared -o $(DIST_DIR)/$(PLUGIN_ID).$(EXT) .

build-linux-amd64:
	mkdir -p $(DIST_DIR)
	docker run --rm --platform linux/amd64 \
		-v "$(CURDIR):/src" -w /src \
		-e CGO_ENABLED=1 -e GOOS=linux -e GOARCH=amd64 \
		golang:1.26-bookworm \
		go build -buildvcs=false -trimpath -buildmode=c-shared -o $(LINUX_LIB) .

test:
	$(GO) test -race ./...
	$(GO) vet ./...

clean:
	rm -rf $(DIST_DIR)
