#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p templates
fetch() {
    if [[ ! -s "$1" ]]; then
        curl -fsSL --limit-rate 10M --retry 3 "$2" -o "$1.part"
        mv "$1.part" "$1"
    fi
}
for obj in j0021+0052 j0036-3333 j0823+2806 j1144+4012 j1416+1223; do
    fetch "$obj.fits" "https://archive.stsci.edu/hlsps/classy/$obj/hlsp_classy_hst_cos_${obj}_multi_v1_coadded.fits"
done
revision=99318a7f4591acdba5b1ce02cc35d5b944fcba16
for age in 01 02 03 04 05 08 10 15 20 40; do
    for metal in 0001 0002 0008 0014; do
        name="${age}MYR_${metal}Z.dat"
        fetch "templates/$name" "https://raw.githubusercontent.com/asalda/FiCUS/$revision/inputs/ssp_bases/SB99/SB99_HIRES_NEBoff/$name"
    done
done
if [[ -s checksums.txt ]]; then sha256sum --check checksums.txt; fi
