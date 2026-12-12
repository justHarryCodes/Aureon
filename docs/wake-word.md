# Wake word

Aureon has two wake-word engines. Pick one with `WAKE_ENGINE` in `.env`.

## `whisper` (default)

Works with “Aureon” straight away. It ignores silence, and when it hears a short
burst of speech it transcribes it with the tiny Whisper model and checks for the name.
Common misspellings such as “Aurion” and “Orion” also count; add your own to
`WAKE_WORDS` if needed.

It costs some CPU each time you speak near the microphone, and reacts after you
pause rather than instantly. In return you can say “Aureon, what's the weather?” in
one breath.

## `openwakeword`

openWakeWord runs a tiny neural network on every 80 ms of audio. It reacts almost
instantly and uses very little CPU, which makes it the better choice for always-on
use and the Jetson later. It needs a model for the exact phrase.

To try it with a built-in phrase:

```
WAKE_ENGINE=openwakeword
OPENWAKEWORD_MODEL=hey_jarvis
```

To train a free custom “Hey Aureon” model:

1. Open the openWakeWord automatic training notebook linked from the
   [openWakeWord README](https://github.com/dscripka/openWakeWord#training-new-models)
   in Google Colab (free).
2. Enter `hey aureon` as the target phrase and run it. It generates synthetic speech
   and trains a model in about an hour.
3. Download the `.onnx` file into `models\wakeword\hey_aureon.onnx`.
4. Set `OPENWAKEWORD_MODEL=./models/wakeword/hey_aureon.onnx` and adjust
   `WAKE_THRESHOLD` (higher = fewer false wakes).
