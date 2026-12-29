# Runs in Termux, where the app types it or the user pastes it. The app fills in the @...@ and shows what `tell` says.
set -e
dir=~/.miniskydive
bin=$dir/claude
export CC_SKIP_UPDATE_CHECK=1 BROWSER=$dir/browser
tell() { { echo "@KEY@ $*" > /dev/tcp/127.0.0.1/@PORT@; } 2>/dev/null; }
end() { trap - EXIT; kill $watch 2>/dev/null; echo "MiniSkydive: $*"; tell "end $*" || true; }
trap 'end failed' EXIT

# Ends all this once the app no longer listens. The app in turn sees that Termux is still there, and how much of Claude Code is.
while tell "alive $(stat -c %s "$dir"/*.zst 2>/dev/null)"; do sleep 1; done && kill 0 &
watch=$!

# First, as the app takes an answer of the bridge for the end of this. `$`, because this script's own command line holds the name too.
pkill -f '/\.miniskydive/bridge\.py$' && sleep 1

get() {
    # `pkg` would look for the best mirror by trying many at once, and Android ends an app with more than 32 processes.
    export TERMUX_PKG_NO_MIRROR_SELECT=1
    for again in 1 2 3 4; do
        # It is not broken off with the rest, as that could leave Termux in need of a repair.
        (trap '' TERM; pkg install -y -o DPkg::Lock::Timeout=120 -o Dpkg::Options::=--force-confold -o APT::Install-Recommends=false "$@") && return
        sleep 3
        (. "$(find "$PREFIX/etc/termux/mirrors" -type f ! -name '*.dpkg-*' | shuf -n 1)"; echo "deb $MAIN stable main" > "$PREFIX/etc/apt/sources.list") || true
    done
    return 1
}

# Anthropic has no Claude Code for Android. The one for Linux runs unchanged, as its terms ask for, if Termux's glibc starts it.
install_claude() {
    case $(dpkg --print-architecture) in
        aarch64) cpu=arm64 loader=ld-linux-aarch64.so.1 ;;
        x86_64) cpu=x64 loader=ld-linux-x86-64.so.2 ;;
        *) end "Claude Code needs a 64-bit device"; exit 1 ;;
    esac
    get glibc-repo && apt-get update && get glibc resolv-conf zstd curl || return 1
    ln -sf "$PREFIX/etc/resolv.conf" "$PREFIX/etc/hosts" "$PREFIX/glibc/etc/" || return 1 # else that glibc finds no server
    url=https://downloads.claude.ai/claude-code-releases
    version=$(curl -fsS --retry 3 $url/stable) || return 1
    url=$url/$version
    sum=$(curl -fsS --retry 3 "$url/manifest.json" | python -c "import json, sys; print(json.load(sys.stdin)['platforms']['linux-$cpu']['checksum'])") || return 1
    url=$url/linux-$cpu/claude.zst
    size=$(curl -fsSI --retry 3 "$url" | tr -d '\r' | sed -n 's/^[Cc]ontent-[Ll]ength: //p')
    tell "size $size" || true
    zst=$dir/$version.zst
    find "$dir" -name '*.zst' ! -path "$zst" -delete
    whole() { [ "$(stat -c %s "$zst" 2>/dev/null)" = "$size" ]; }
    for again in 1 2 3 4 5; do # each goes on where the last one broke off, also one of an earlier run
        whole && break
        curl -f --progress-bar -C - -o "$zst" "$url" || sleep 2
    done
    whole || return 1
    { zstd -dqf "$zst" -o "$bin.new" && echo "$sum  $bin.new" | sha256sum -c -; } || { rm -f "$zst"; return 1; }
    (unset LD_PRELOAD; "$PREFIX/glibc/lib/$loader" "$bin.new" --version) || { why=cannot-start; rm "$bin.new"; return 1; }
    mv "$bin.new" "$bin"
    rm "$zst"
    cat > "$PREFIX/bin/claude" <<END
#!$PREFIX/bin/sh
# Made by MiniSkydive. An update would bring a program that cannot start by itself, so the app replaces $bin instead.
unset LD_PRELOAD
export DISABLE_UPDATES=1
exec $PREFIX/glibc/lib/$loader --argv0 claude $bin "\$@"
END
    chmod 755 "$PREFIX/bin/claude"
}

mkdir -p "$dir/skydive_agent/llm"
chmod 700 "$dir"
if ! python -c 'import httpx' 2>/dev/null; then
    get python python-pip || true
    pip install httpx || { end offline; exit 1; }
fi
# Its own copy is replaced after a month. One that the user installed is left alone.
if ! command -v claude >/dev/null || { grep -qs '/\.miniskydive/' "$PREFIX/bin/claude" && [ -z "$(find "$bin" -mtime -30 2>/dev/null)" ]; }; then
    install_claude || claude --version || { end "${why:-offline}"; exit 1; }
fi

# Only the app may open a page while it is in front.
cat > "$dir/browser" <<END
#!$PREFIX/bin/bash
echo "@KEY@ open \$1" > /dev/tcp/127.0.0.1/@PORT@
END
chmod 700 "$dir/browser"
claude auth status >/dev/null 2>&1 || claude auth login || { end signed-out; exit 1; }

cat > "$dir/bridge.py" <<'MINISKYDIVE_END'
@BRIDGE@
MINISKYDIVE_END
cat > "$dir/skydive_agent/llm/claude_code.py" <<'MINISKYDIVE_END'
@TRANSPORT@
MINISKYDIVE_END
echo '@KEY@' > "$dir/key"
echo '(nohup python ~/.miniskydive/bridge.py </dev/null >/dev/null 2>>~/.miniskydive/log &)' > "$dir/start.sh"

# Opening Termux is then enough to start it.
grep -qsF '.miniskydive/' ~/.bashrc || printf '\n%s\n' '. ~/.miniskydive/start.sh' >> ~/.bashrc
. "$dir/start.sh"
for _ in 1 2 3 4 5 6 7 8 9 10; do
    sleep 1
    # An old one that was not ended would answer too, but refuse the key.
    if python -c 'import httpx; assert httpx.get("http://127.0.0.1:47113/", headers={"x-api-key": "@KEY@"}).status_code == 404' 2>/dev/null; then
        end OK
        exit
    fi
done
tail -n 5 "$dir/log"
end "$(tail -n 1 "$dir/log")"
exit 1
