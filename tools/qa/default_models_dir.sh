# shellcheck shell=bash
# Sourced by the release smoke scripts.

# The platform models folder of a lilbee install with default settings.
default_models_dir() {
  case "$(uname -s)" in
    Darwin) echo "$HOME/Library/Application Support/lilbee/models" ;;
    MINGW* | MSYS* | CYGWIN*) echo "$HOME/AppData/Local/lilbee/models" ;;
    *) echo "$HOME/.local/share/lilbee/models" ;;
  esac
}
