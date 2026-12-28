# Runs in Termux, where the app types it or the user pastes it. The app fills in the @...@ and waits for the line with @RUN@.
set -e
say() { echo "MiniSkydive: $* @RUN@"; }
trap '[ $? = 0 ] || say failed' EXIT
dir=~/.miniskydive
bin=$dir/claude
export CC_SKIP_UPDATE_CHECK=1 BROWSER=termux-open-url

# First, as the app takes an answer of the bridge for the end of this. `$`, because this script's own command line holds the name too.
pkill -f '/\.miniskydive/bridge\.py$' && sleep 1

get() {
    for again in '' --check-mirror --check-mirror --check-mirror; do # which picks another mirror, as some are overloaded
        pkg $again install -y -o Dpkg::Options::=--force-confold -o APT::Install-Recommends=false "$@" && return
    done
    return 1
}

# Anthropic has no Claude Code for Android. The one for Linux runs unchanged, as its terms ask for, if Termux's glibc starts it.
install_claude() {
    case $(dpkg --print-architecture) in
        aarch64) cpu=arm64 loader=ld-linux-aarch64.so.1 ;;
        x86_64) cpu=x64 loader=ld-linux-x86-64.so.2 ;;
        *) say "Claude Code needs a 64-bit device"; exit 1 ;;
    esac
    get glibc-repo && apt-get update && get glibc resolv-conf zstd curl || return 1
    ln -sf "$PREFIX/etc/resolv.conf" "$PREFIX/etc/hosts" "$PREFIX/glibc/etc/" || return 1 # else that glibc finds no server
    url=https://downloads.claude.ai/claude-code-releases
    url=$url/$(curl -fsS --retry 3 $url/stable) || return 1
    sum=$(curl -fsS --retry 3 "$url/manifest.json" | python -c "import json, sys; print(json.load(sys.stdin)['platforms']['linux-$cpu']['checksum'])") || return 1
    rm -f "$bin.new" "$bin.new.zst"
    for again in 1 2 3 4 5; do # each goes on where the last one broke off
        curl -f --progress-bar -C - -o "$bin.new.zst" "$url/linux-$cpu/claude.zst" && break
        sleep 2
    done
    zstd -dq --rm "$bin.new.zst" && echo "$sum  $bin.new" | sha256sum -c - || return 1
    (unset LD_PRELOAD; "$PREFIX/glibc/lib/$loader" "$bin.new" --version) || return 1
    mv "$bin.new" "$bin"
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
    pip install httpx || { say "Python could not be installed"; exit 1; }
fi
# Its own copy is replaced after a month. One that the user installed is left alone.
if ! command -v claude >/dev/null || { grep -qs '/\.miniskydive/' "$PREFIX/bin/claude" && [ -z "$(find "$bin" -mtime -30 2>/dev/null)" ]; }; then
    install_claude || claude --version || { say "Claude Code could not be installed"; exit 1; }
fi
claude auth status >/dev/null 2>&1 || claude auth login || { say "You are not signed in to Claude"; exit 1; }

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
        say OK
        exit
    fi
done
tail -n 5 "$dir/log"
say "$(tail -n 1 "$dir/log")"
exit 1
