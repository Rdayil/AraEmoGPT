#!/bin/bash
mkdir -p data/raw/ksuemotions
wget -P data/raw/ksuemotions https://faculty.ksu.edu.sa/sites/default/files/ksuemotions.zip && unzip data/raw/ksuemotions/ksuemotions.zip -d data/raw/ksuemotions/
