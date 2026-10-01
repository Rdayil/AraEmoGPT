#!/bin/bash
mkdir -p data/raw/meld
wget -P data/raw/meld https://affective-meld.github.io/MELD.Raw.tar.gz && tar -xzf data/raw/meld/MELD.Raw.tar.gz -C data/raw/meld/
