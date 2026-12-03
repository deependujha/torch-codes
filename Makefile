.PHONY: setup serve build

setup:
	cargo install mdbook --version 0.5.4
	cargo install mdbook-pagetoc --version 0.3.0

serve:
	mdbook serve --open

build:
	mdbook build
