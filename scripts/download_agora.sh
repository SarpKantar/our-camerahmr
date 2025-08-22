#!/bin/bash

# URL encoding function
urle() {
    [[ "${1}" ]] || return 1
    local LANG=C i x
    for (( i = 0; i < ${#1}; i++ )); do
        x="${1:i:1}"
        [[ "${x}" == [a-zA-Z0-9.~-] ]] && echo -n "${x}" || printf '%%%02X' "'${x}"
    done
    echo
}

# Get credentials
read -p "Username: " username
read -p "Password: " password

# URL encode credentials
username=$(urle "$username")
password=$(urle "$password")

# Download files
wget --post-data "username=$username&password=$password" 'https://download.is.tue.mpg.de/download.php?domain=agora&resume=1&sfile=agora-bfh.npz' -O 'agora-bfh.npz' --no-check-certificate --continue
wget --post-data "username=$username&password=$password" 'https://download.is.tue.mpg.de/download.php?domain=agora&resume=1&sfile=agora-body.npz' -O 'agora-body.npz' --no-check-certificate --continue
wget --post-data "username=$username&password=$password" 'https://download.is.tue.mpg.de/download.php?domain=agora&resume=1&sfile=training_smplx_agora.npz' -O 'training_smplx_agora.npz' --no-check-certificate --continue

echo "Download script completed!"