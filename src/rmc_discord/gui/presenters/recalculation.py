"""Recalculation application presenter."""

from rmc_discord.gui.presenters.base_presenter import BasePresenter


class RecalculationPresenter(BasePresenter):
    def __init__(self, view, model):
        super().__init__(view, model)
        self.view.connect_recalculate(self.recalculate)
        self.view.connect_style(self.redraw)
        self.view.connect_quantity(self.quantity_changed)
        model.session.correlations_changed.connect(self.correlations_changed)

    def correlations_changed(self):
        self.view.set_quantities(self.model.channels())
        if self.model.result is not None:  # drawn from an earlier fit: clear it rather than show it as current
            self.model.result = None
            self.view.set_result_info("Refined again: recalculate to compare the new fit.")
            self.redraw()
        sample = self.model.session.sample
        if sample is not None and "q_range" in sample.info:
            self.view.set_q_range(*sample.info["q_range"])
        if sample is not None and "bragg_radius" in sample.info:
            self.view.set_bragg_radius(sample.info["bragg_radius"])

    def recalculate(self):
        s = self.model.session
        if s.volume is None or s.fit is None:
            return self.update_status("Refine the correlations first (Refinement).")
        params = self.view.get_parameters()
        if params is None or params[0] is None:
            return self.update_invalid()
        self.update_processing("Recalculating.", 5)
        self.run_task(self.model.recalculate, self.recalculate_complete, *params)

    def quantity_changed(self, *args):
        """Show another channel of the same fit on the same plane."""
        if self.model.result is not None and self.model.session.fit is not None:
            self.recalculate()

    def recalculate_complete(self, res):
        self.model.result = res
        self.model.session.recalculated.emit()
        self.view.set_result_info(f"{res['n']:,} points: χ²/N {res['chi2']:.3g}; Pearson r {res['r']:.3f} with "
                                  f"background, {res['r_diffuse']:.3f} without; scale {res['scale']:.3g}.")
        self.view.camera_position = None
        self.redraw()
        self.view.reset_view()
        self.update_complete("Recalculated!")

    def redraw(self, *args):
        self.view.draw_planes(self.model.result)
        self.view.draw_surface(self.model.result)
