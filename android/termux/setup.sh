# Runs in Termux, where the app types it or the user pastes it. The app fills in the @...@ and waits for the line with @RUN@.
set -e
say() { echo "MiniSkydive: $* @RUN@"; }
trap '[ $? = 0 ] || say failed' EXIT
dir=~/.miniskydive
command -v claude >/dev/null || { say "Claude Code is not installed in Termux"; exit 1; }
export CC_SKIP_UPDATE_CHECK=1
claude auth status >/dev/null 2>&1 || claude auth login
if ! python -c 'import httpx' 2>/dev/null; then
    for again in '' --check-mirror --check-mirror --check-mirror; do # which picks another mirror, as some are overloaded
        pkg $again install -y -o Dpkg::Options::=--force-confold -o APT::Install-Recommends=false python python-pip && break
    done
    pip install httpx || { say "Python could not be installed"; exit 1; }
fi

mkdir -p "$dir/skydive_agent/llm"
chmod 700 "$dir"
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
# Only at the end, because this script's own command line holds the name too.
pkill -f '/\.miniskydive/bridge\.py$' && sleep 1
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
