//! Kira's desktop backend stops its stream manager asynchronously. A gamelib
//! can be unloaded immediately after shutdown, so own the CPAL stream directly:
//! dropping it stops the callback before the DLL's code disappears.
use cpal::{
    traits::{DeviceTrait, HostTrait, StreamTrait},
    Device, FromSample, SampleFormat, SizedSample, Stream, StreamConfig, SupportedStreamConfig,
};
use kira::manager::backend::{Backend, Renderer};

type Error = Box<dyn std::error::Error>;

pub(super) enum Output {
    Ready(Device, SupportedStreamConfig),
    Playing { _stream: Stream },
}

impl Backend for Output {
    type Settings = ();
    type Error = Error;

    fn setup((): ()) -> Result<(Self, u32), Error> {
        let device = cpal::default_host()
            .default_output_device()
            .ok_or("no default audio output")?;
        let config = device.default_output_config()?;
        let rate = config.sample_rate().0;
        Ok((Self::Ready(device, config), rate))
    }

    fn start(&mut self, renderer: Renderer) -> Result<(), Error> {
        let Self::Ready(device, format) = self else {
            return Err("audio output already started".into());
        };
        let config = format.config();
        let stream = match format.sample_format() {
            SampleFormat::F32 => output_stream::<f32>(device, &config, renderer),
            SampleFormat::I16 => output_stream::<i16>(device, &config, renderer),
            SampleFormat::U16 => output_stream::<u16>(device, &config, renderer),
            SampleFormat::I32 => output_stream::<i32>(device, &config, renderer),
            other => return Err(format!("unsupported audio output format: {other}").into()),
        }?;
        stream.play()?;
        *self = Self::Playing { _stream: stream };
        Ok(())
    }
}

fn output_stream<T: SizedSample + FromSample<f32>>(
    device: &Device,
    config: &StreamConfig,
    mut renderer: Renderer,
) -> Result<Stream, cpal::BuildStreamError> {
    let channels = usize::from(config.channels);
    device.build_output_stream(
        config,
        move |samples: &mut [T], _| {
            renderer.on_start_processing();
            for frame in samples.chunks_exact_mut(channels) {
                let out = renderer.process();
                if channels == 1 {
                    frame[0] = T::from_sample((out.left + out.right) * 0.5);
                } else {
                    frame[0] = T::from_sample(out.left);
                    frame[1] = T::from_sample(out.right);
                    frame[2..].fill(T::EQUILIBRIUM);
                }
            }
        },
        |err| log::warn!("[gold/sound] audio output: {err}"),
        None,
    )
}
