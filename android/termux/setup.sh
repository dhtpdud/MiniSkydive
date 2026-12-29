# Runs in Termux, where the app types it or the user pastes it. The app fills in the @...@ and shows what `tell` says.
set -e
dir=~/.miniskydive
bin=$dir/claude
export CC_SKIP_UPDATE_CHECK=1 BROWSER=$dir/browser
tell() { { echo "@KEY@ $*" > /dev/tcp/127.0.0.1/@PORT@; } 2>/dev/null; }
end() { trap - EXIT; kill $watch 2>/dev/null; echo "MiniSkydive: $*"; tell "end $*" || true; }
trap 'end failed' EXIT

# Ends all this once the app no longer listens. The app in turn sees that Termux is still there, and how much of Claude Code is.
while tell "alive $(stat -c %s "$dir"/*.part 2>/dev/null)"; do sleep 1; done && kill 0 &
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

case $(dpkg --print-architecture) in
    aarch64) cpu=arm64 loader=ld-linux-aarch64.so.1 ;;
    x86_64) cpu=x64 loader=ld-linux-x86-64.so.2 ;;
    *) cpu= ;; # 32-bit
esac

# Loads $url, which has $size bytes, into $part. Each try goes on where the last one broke off, also one of an earlier run.
download() {
    tell "size $size" || true
    find "$dir" -name '*.part' ! -path "$part" -delete
    for again in 1 2 3 4 5 6; do
        [ "$(stat -c %s "$part" 2>/dev/null)" = "$size" ] && return
        [ $again = 6 ] || curl -f --progress-bar -C - -o "$part" "$url" || sleep 2
    done
    return 1
}

# Anthropic has no Claude Code for Android. The one for Linux runs unchanged, as its terms ask for, if Termux's glibc starts it.
install_claude() {
    get glibc-repo && apt-get update && get glibc resolv-conf zstd curl || return 1
    ln -sf "$PREFIX/etc/resolv.conf" "$PREFIX/etc/hosts" "$PREFIX/glibc/etc/" || return 1 # else that glibc finds no server
    url=https://downloads.claude.ai/claude-code-releases
    version=$(curl -fsS --retry 3 $url/stable) || return 1
    url=$url/$version
    sum=$(curl -fsS --retry 3 "$url/manifest.json" | python -c "import json, sys; print(json.load(sys.stdin)['platforms']['linux-$cpu']['checksum'])") || return 1
    url=$url/linux-$cpu/claude.zst
    size=$(curl -fsSI --retry 3 "$url" | tr -d '\r' | sed -n 's/^[Cc]ontent-[Ll]ength: //p')
    part=$dir/$version.part
    download || return 1
    { zstd -dqf "$part" -o "$bin.new" && echo "$sum  $bin.new" | sha256sum -c -; } || { rm -f "$part"; return 1; }
    (unset LD_PRELOAD; "$PREFIX/glibc/lib/$loader" "$bin.new" --version) || { why=cannot-start; rm "$bin.new"; return 1; }
    mv "$bin.new" "$bin"
    rm "$part"
    cat > "$PREFIX/bin/claude" <<END
#!$PREFIX/bin/sh
# Made by MiniSkydive. An update would bring a program that cannot start by itself, so the app replaces $bin instead.
unset LD_PRELOAD
export DISABLE_UPDATES=1
exec $PREFIX/glibc/lib/$loader --argv0 claude $bin "\$@"
END
    chmod 755 "$PREFIX/bin/claude"
}

# The last Claude Code that Anthropic published for Node, and so for any processor. All newer ones are programs for 64-bit ones.
install_claude_for_node() {
    get nodejs-lts libc++ openssl c-ares zlib curl || return 1 # the libraries that Termux comes with are too old for this Node
    version=2.1.112
    url=https://registry.npmjs.org/@anthropic-ai/claude-code/-/claude-code-$version.tgz
    size=18679326
    part=$dir/$version.part
    download || return 1
    { echo "f4552027410ebc82f2848ab114a35596279b8948cbebc770a445b77864927b4be4543275739a8c0cd59cdb6816df3903ef3440aad7d03d21afd2de2f30cd833c  $part" | sha512sum -c - && mkdir -p "$bin" && tar xzf "$part" -C "$bin"; } || { rm -f "$part"; return 1; }
    node "$bin/package/cli.js" --version || { why=cannot-start; return 1; }
    rm "$part"
    cat > "$PREFIX/bin/claude" <<END
#!$PREFIX/bin/sh
# Made by MiniSkydive. An update would bring a program that a 32-bit device cannot start.
export DISABLE_AUTOUPDATER=1
export CLAUDE_CODE_MAX_RETRIES=4 # else it tries a refused sign-in for minutes
# What the plain names mean, as on other devices. By itself it would take the models of April 2026.
export ANTHROPIC_DEFAULT_SONNET_MODEL=claude-sonnet-5-6 ANTHROPIC_DEFAULT_OPUS_MODEL=claude-opus-5-6 ANTHROPIC_DEFAULT_HAIKU_MODEL=claude-haiku-5-5
exec node $bin/package/cli.js "\$@"
END
    chmod 755 "$PREFIX/bin/claude"
}

# A TV may have no browser, and typing a password with its remote control is no fun. There the user signs in with their phone.
sign_in() {
    if [ -z "@PHONE@" ]; then
        claude auth login
        return
    fi
    python -c 'import pyte, segno' 2>/dev/null || pip install pyte segno || { why=offline; return 1; }
    cat > "$dir/login.py" <<'MINISKYDIVE_END'
@LOGIN@
MINISKYDIVE_END
    python "$dir/login.py"
}

mkdir -p "$dir/skydive_agent/llm"
chmod 700 "$dir"
if ! python -c 'import httpx' 2>/dev/null; then
    get python python-pip || true
    pip install httpx || { end offline; exit 1; }
fi
# Its own copy is replaced after a month, if there are newer ones. One that the user installed is left alone.
if ! command -v claude >/dev/null || { [ "$cpu" ] && grep -qs '/\.miniskydive/' "$PREFIX/bin/claude" && [ -z "$(find "$bin" -mtime -30 2>/dev/null)" ]; }; then
    if [ "$cpu" ]; then install_claude; else install_claude_for_node; fi || claude --version || { end "${why:-offline}"; exit 1; }
fi

# Only the app may open a page while it is in front.
cat > "$dir/browser" <<END
#!$PREFIX/bin/bash
echo "@KEY@ open \$1" > /dev/tcp/127.0.0.1/@PORT@
END
chmod 700 "$dir/browser"
# The token is good for a year. bridge.py leaves `signed-out` when Claude has refused it, or another sign-in.
find "$dir" -name token -mtime +360 -delete
[ ! -e "$dir/signed-out" ] || rm -f "$dir/token"
token='[ ! -s ~/.miniskydive/token ] || export CLAUDE_CODE_OAUTH_TOKEN=$(cat ~/.miniskydive/token)'
eval "$token"
{ [ ! -e "$dir/signed-out" ] && claude auth status >/dev/null 2>&1; } || sign_in || { end "${why:-signed-out}"; exit 1; }
rm -f "$dir/signed-out"

cat > "$dir/bridge.py" <<'MINISKYDIVE_END'
@BRIDGE@
MINISKYDIVE_END
cat > "$dir/skydive_agent/llm/claude_code.py" <<'MINISKYDIVE_END'
@TRANSPORT@
MINISKYDIVE_END
echo '@KEY@' > "$dir/key"
echo "($token; nohup python ~/.miniskydive/bridge.py </dev/null >/dev/null 2>>~/.miniskydive/log &)" > "$dir/start.sh"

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
