// A 16 kHz AudioContext resamples the microphone before this node runs.
class MicFrames extends AudioWorkletProcessor {
  constructor() {
    super();
    if (sampleRate !== 16000) throw new Error("Expected 16 kHz capture context");
    this.pcm = new DataView(new ArrayBuffer(32000));
    this.at = 0;
    this.power = 0;
    this.credits = 2;
    this.port.onmessage = () => { this.credits++; };
  }

  process(inputs, outputs) {
    const channel = inputs[0]?.[0];
    // Some capture devices temporarily disconnect when the OS mutes them.
    // Count the output quantum as silence so the model keeps its 1 Hz cadence.
    const count = channel ? channel.length : outputs[0][0].length;
    for (let i = 0; i < count; i++) {
      const v = channel ? Math.min(1, Math.max(-1, channel[i])) : 0;
      this.pcm.setInt16(2 * this.at++, Math.round(v * (v < 0 ? 32768 : 32767)), true);
      this.power += v * v;
      if (this.at % 800 === 0) {
        if (this.credits) this.port.postMessage(Math.sqrt(this.power / 800));
        this.power = 0;
      }
      if (this.at === 16000) {
        if (this.credits > 0) {
          this.credits--;
          const frame = this.pcm.buffer;
          this.port.postMessage(frame, [frame]);
          this.pcm = new DataView(new ArrayBuffer(32000));
        } else {
          this.port.postMessage(null); // stalled main thread, keep memory bounded
        }
        this.at = 0;
      }
    }
    // Outputs stay zeroed so the mic is never monitored through the speaker.
    return true;
  }
}
registerProcessor("mic-frames", MicFrames);
