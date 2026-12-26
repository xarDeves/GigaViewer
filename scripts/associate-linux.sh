#!/bin/sh
# SPDX-License-Identifier: MIT OR Apache-2.0
#
# Associates JPEG XL images (.jxl and .jpegxl) with GigaViewer on Linux and
# makes it the default handler for image/jxl in the current user's desktop
# session. No administrator rights are required.
#
# Usage:
#   scripts/associate-linux.sh            install the desktop entry and default
#   scripts/associate-linux.sh --remove   remove the desktop entry and default
#
# The desktop entry runs $GIGAVIEWER_BIN when set, otherwise `gigaviewer` from
# PATH, falling back to the repository's target/release/gigaviewer.
set -eu

usage() {
    cat <<'EOF'
Usage: scripts/associate-linux.sh [--remove]

Without options, installs ~/.local/share/applications/gigaviewer.desktop and
sets GigaViewer as the default handler for image/jxl (JPEG XL). With --remove,
removes both again.

Set GIGAVIEWER_BIN to choose the executable named in the desktop entry.
EOF
}

mode=install
case "${1:-}" in
    "") ;;
    --remove) mode=remove ;;
    -h | --help)
        usage
        exit 0
        ;;
    *)
        echo "associate-linux.sh: unknown option: $1" >&2
        usage >&2
        exit 2
        ;;
esac
if [ "$#" -gt 1 ]; then
    echo "associate-linux.sh: too many arguments" >&2
    usage >&2
    exit 2
fi

data_home=${XDG_DATA_HOME:-${HOME:?HOME must be set}/.local/share}
config_home=${XDG_CONFIG_HOME:-$HOME/.config}
apps_dir=$data_home/applications
desktop_name=gigaviewer.desktop
desktop_file=$apps_dir/$desktop_name
mimeapps=$config_home/mimeapps.list

refresh_desktop_db() {
    if command -v update-desktop-database >/dev/null 2>&1; then
        update-desktop-database -q "$apps_dir" 2>/dev/null || true
    fi
}

remove_mimeapps_entry() {
    [ -f "$mimeapps" ] || return 0
    tmp="$mimeapps.tmp.$$"
    if sed '/^image\/jxl=gigaviewer\.desktop;*$/d' "$mimeapps" >"$tmp"; then
        if cmp -s "$mimeapps" "$tmp"; then
            rm -f "$tmp"
        else
            mv -f "$tmp" "$mimeapps"
        fi
    else
        rm -f "$tmp"
        return 1
    fi
}

if [ "$mode" = remove ]; then
    rm -f "$desktop_file"
    refresh_desktop_db
    remove_mimeapps_entry
    echo "Removed GigaViewer JPEG XL association ($desktop_file)."
    exit 0
fi

resolve_binary() {
    if [ -n "${GIGAVIEWER_BIN:-}" ]; then
        bin=$GIGAVIEWER_BIN
    elif command -v gigaviewer >/dev/null 2>&1; then
        bin=$(command -v gigaviewer)
    else
        root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
        bin=$root/target/release/gigaviewer
    fi
    case "$bin" in
        */*)
            if [ ! -x "$bin" ]; then
                echo "associate-linux.sh: executable not found: $bin" >&2
                exit 1
            fi
            case "$bin" in
                /*) ;;
                *) bin=$(CDPATH= cd -- "$(dirname -- "$bin")" && pwd)/$(basename -- "$bin") ;;
            esac
            ;;
        *)
            echo "associate-linux.sh: not an executable path: $bin" >&2
            exit 1
            ;;
    esac
    if [ ! -x "$bin" ]; then
        echo "associate-linux.sh: not executable: $bin" >&2
        exit 1
    fi
    printf '%s\n' "$bin"
}

bin=$(resolve_binary)
quoted_bin=$(printf '%s' "$bin" | sed 's/[\\"`$]/\\&/g')

if ! command -v xdg-mime >/dev/null 2>&1 && ! command -v gio >/dev/null 2>&1; then
    echo "associate-linux.sh: xdg-mime (xdg-utils) or gio is required" >&2
    exit 1
fi

mkdir -p "$apps_dir"
tmp=$desktop_file.tmp.$$
trap 'rm -f "$tmp"' EXIT HUP INT TERM
cat >"$tmp" <<EOF
[Desktop Entry]
Type=Application
Name=GigaViewer
Comment=View huge JPEG and JPEG XL images
Exec="$quoted_bin" %f
Icon=image-x-generic
Terminal=false
Categories=Graphics;Viewer;
MimeType=image/jxl;
StartupNotify=true
EOF
chmod 0644 "$tmp"
mv -f "$tmp" "$desktop_file"
trap - EXIT HUP INT TERM
refresh_desktop_db

if command -v xdg-mime >/dev/null 2>&1; then
    xdg-mime default "$desktop_name" image/jxl
    current=$(xdg-mime query default image/jxl)
else
    gio mime image/jxl "$desktop_name" >/dev/null
    current=$(gio mime image/jxl | sed -n 's/^Default application for .*: //p')
fi
if [ "$current" != "$desktop_name" ]; then
    echo "associate-linux.sh: default handler for image/jxl is '$current', expected $desktop_name" >&2
    exit 1
fi

echo "Installed $desktop_file"
echo "GigaViewer ($bin) is now the default handler for image/jxl (JPEG XL)."
