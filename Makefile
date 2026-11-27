CARGO ?= cargo

.PHONY: all build test fmt clippy bench clean

all: build

build:
	$(CARGO) build --release

test:
	$(CARGO) test

fmt:
	$(CARGO) fmt --check

clippy:
	$(CARGO) clippy --all-targets -- -D warnings

bench:
	$(CARGO) run --release --bin bench

clean:
	$(CARGO) clean
