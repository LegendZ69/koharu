//! Keeps the canvas in step with the interface's frames. The interface asks
//! for the canvas's layout as its own changes, and CEF paints the frame with
//! that layout a frame or more later, so the window shows the canvas as
//! before until then: sooner, the window's black would show where the frame
//! before still leaves room for the canvas, and the reader's spread would
//! squeeze into the editor. CEF doesn't say which change a frame shows, so
//! it's the first frame to arrive after the asking; one the interface began
//! before, as an animation's, can still come first.

use koharu_canvas::{Canvas, Rect};

use super::Screen;

#[derive(Default)]
pub struct Lockstep {
    /// The page's frames CEF has painted, shown or not yet.
    arrived: u64,
    /// The frames that had arrived when the interface asked for a layout its
    /// frame shown doesn't have yet.
    asked: Option<u64>,
    /// The pages the interface asked to show that are on their way.
    showing: usize,
    /// The canvas as the window last showed it, and where, in physical
    /// pixels.
    shown: Option<(wgpu::Texture, Rect)>,
    /// Monotonic revision incremented whenever `shown` is redrawn, replaced,
    /// moved, or cleared so the compositor knows when Layer 0 actually changed.
    canvas_revision: u64,
}

impl Lockstep {
    /// Numbers a frame CEF painted.
    pub fn arrive(&mut self) -> u64 {
        self.arrived += 1;
        self.arrived
    }

    /// The interface asked for another layout, which its next frame has.
    pub fn ask(&mut self) {
        self.asked.get_or_insert(self.arrived);
    }

    /// Whether the interface's frames wait: one with a new layout waits a
    /// moment for a page the interface asked to show with it, as a
    /// compositor waits for a surface it embeds, so the reader shows with
    /// its spread.
    pub fn holds(&self) -> bool {
        self.asked.is_some() && self.showing > 0
    }

    /// The interface's `frame`th frame shows, with any layout asked for
    /// before it.
    pub fn settle(&mut self, frame: u64) {
        self.asked.take_if(|after| frame > *after);
    }

    /// The canvas as the window shows it at `viewport`'s corner, in physical
    /// pixels, together with its monotonic revision: as before until the
    /// interface's frame lays it out anew. The project closes before the
    /// interface leaves it, so a closed project's page stays as long as the
    /// interface leaves it room.
    pub fn picture(
        &mut self,
        canvas: Option<&mut Canvas>,
        viewport: Rect,
    ) -> (Option<(&wgpu::Texture, Rect)>, u64) {
        if self.asked.is_none() {
            if viewport.is_zero_area() {
                if self.shown.take().is_some() {
                    self.canvas_revision += 1;
                }
            } else if let Some(canvas) = canvas {
                let mut redrew = false;
                match canvas.draw() {
                    Ok(Some(_)) => redrew = true,
                    Ok(None) => {}
                    Err(error) => tracing::error!("failed to draw the canvas: {error:#}"),
                }
                let next = canvas.texture().map(|texture| {
                    let size = (f64::from(texture.width()), f64::from(texture.height()));
                    (
                        texture.clone(),
                        Rect::from_origin_size(viewport.origin(), size),
                    )
                });
                let changed = redrew
                    || match (&self.shown, &next) {
                        (None, None) => false,
                        (Some((old_tex, old_rect)), Some((new_tex, new_rect))) => {
                            old_tex != new_tex || old_rect != new_rect
                        }
                        _ => true,
                    };
                if changed {
                    self.canvas_revision += 1;
                }
                self.shown = next;
            }
        }
        (
            self.shown.as_ref().map(|(texture, rect)| (texture, *rect)),
            self.canvas_revision,
        )
    }

    /// Lets the canvas's picture go with the GPU it was on.
    pub fn lose(&mut self) {
        if self.shown.take().is_some() {
            self.canvas_revision += 1;
        }
    }
}

/// A page the interface asked to show, on its way until this drops.
pub struct Showing(Screen);

impl Screen {
    /// Counts a page the interface asked to show as on its way, until the
    /// guard drops.
    pub fn showing(&self) -> Showing {
        self.change(|main| main.lockstep.showing += 1);
        Showing(self.clone())
    }
}

impl Drop for Showing {
    fn drop(&mut self) {
        self.0.change(|main| {
            main.lockstep.showing = main.lockstep.showing.saturating_sub(1);
        });
    }
}
