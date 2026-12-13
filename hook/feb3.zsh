zmodload zsh/datetime
FEB3_DIR=~/.feb3; mkdir -p "$FEB3_DIR"

feb3_preexec() {
  FEB3_CMD="$1"
  FEB3_START=$EPOCHREALTIME
  [[ -n "$FEB3_REC" ]] && printf '\e]7700;feb3;start;%s\a' "$FEB3_START"
}

feb3_precmd() {
  local code=$?
  [[ -z "$FEB3_CMD" ]] && return
  [[ -n "$FEB3_REC" ]] && printf '\e]7700;feb3;end;%s;%s\a' "$FEB3_START" "$code"
  local branch=$(git rev-parse --abbrev-ref HEAD 2>/dev/null)
  local b64=$(printf '%s' "$FEB3_CMD" | base64 | tr -d '\n')
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$FEB3_START" "$code" "$PWD" "$branch" "$b64" "$FEB3_REC" >> "$FEB3_DIR/commands.log"
  FEB3_CMD=""
}

autoload -Uz add-zsh-hook
add-zsh-hook preexec feb3_preexec
add-zsh-hook precmd  feb3_precmd

if [[ -z "$FEB3_REC" && -o interactive && -z "$FEB3_OFF" ]]; then
  mkdir -p "$FEB3_DIR/sessions"
  export FEB3_REC="$FEB3_DIR/sessions/$(date +%Y%m%d-%H%M%S)-$$.typescript"
  script -q -F "$FEB3_REC"
  unset FEB3_REC
fi