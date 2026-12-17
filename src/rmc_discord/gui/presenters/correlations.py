"""Correlations application presenter."""

from rmc_discord.gui.presenters.base_presenter import BasePresenter


class CorrelationsPresenter(BasePresenter):
    def __init__(self, view, model):
        super().__init__(view, model)
        self.view.connect_channel(self.show_channel)
        self.view.connect_filter(self.update_display)
        self.view.connect_slice(self.update_slice)
        self.view.connect_save(self.save)
        self.view.connect_csv(self.write_csv)
        self.view.connect_cut(self.update_cut)
        self.view.connect_cut_csv(self.write_cut)
        model.session.correlations_changed.connect(self.correlations_changed)
        self.quantity = None
        self.normalized = False

    def correlations_changed(self):
        self.view.set_quantities(self.model.available())
        if self.model.available():
            self.view.camera_position = None
            self.show_channel()
            self.view.reset_view()
        else:
            self.model.shown = None
            self.view.set_compute_info("Refine the correlations first (Refinement).")

    def show_channel(self, *args):
        channel, normalize = self.view.get_channel()
        if channel is None:
            return
        self.model.scale = self.view.get_scale()
        self.model.channel = channel
        self.view.set_difference(self.model.difference())
        self.view.set_occupancy(channel == "occupancy")
        table = self.model.select(channel, normalize)
        self.quantity = table.quantity if table is not None else None
        self.normalized = self.model.normalized
        self.view.set_pairs(self.model.pair_names())
        self.view.set_compute_info(self.model.info())
        self.update_display()

    def update_display(self, *args):
        params = self.view.get_filter()
        if params is None or self.model.shown is None:
            return
        pair, r_min, r_max, size = params
        c = self.model.filtered(pair, r_min, r_max)
        self.view.draw_shells(self.model.shells(pair, r_min, r_max), self.quantity, self.normalized)
        self.view.draw_map(c.r if c is not None else None, c.value if c is not None else None, size)
        self.update_slice()
        self.update_cut()

    def label(self):
        if self.quantity == "spin":
            if self.model.difference():
                return "⟨S·S⟩ (scaled)" if self.model.scale else "s ⟨S·S⟩ (difference data, arb. units)"
            return "⟨S·S⟩"
        if self.normalized:
            return "correlation coefficient"
        return {"occupancy": "⟨δn δn⟩", "displacement": "tr V (Å²)", "bond": "size effect along the bond (Å)",
                "stacking": "g_Δ(E) (arb. units)"}.get(self.quantity, "")

    def update_slice(self, *args):
        params, sl = self.view.get_filter(), self.view.get_slice()
        if params is None or sl is None or self.model.shown is None:
            return
        pair, _, r_max, _ = params
        hkl, d, tol, size = sl
        try:
            plane = self.model.plane(pair, hkl, d, tol, r_max)
        except ValueError as error:
            self.update_status(str(error))
            return
        self.view.draw_slice(plane, self.label(), size)

    def compute_cut(self):
        params, cut = self.view.get_filter(), self.view.get_cut()
        if params is None or cut is None or self.model.shown is None:
            return None, None
        pair, _, r_max, _ = params
        mode, uvw, origin, radius, group, value = cut[:6]
        result = self.model.cut(pair, uvw, origin, radius, r_max, mode, group)
        return result, cut

    def update_cut(self, *args):
        result, cut = self.compute_cut()
        if cut is None:
            return
        mode, uvw, origin, radius, group, value, fold, log, fit, envelope = cut
        xi = None
        if (fit or envelope) and result is not None and len(result["s"]):
            y = result["mean"] if mode == "projection" and value == "mean" else result["value"]
            e = result["mean_error"] if mode == "projection" and value == "mean" else result["error"]
            xi = self.model.correlation_length(result["s"], y, e)
            if xi is None:
                self.update_status("Too few points beyond s = 0, or no decay, for a correlation length.")
            elif xi["xi"] > xi["span"]:
                self.update_status(f"ξ = {xi['xi']:.3g} Å is longer than the cut ({xi['span']:.3g} Å): "
                                   "only a lower bound.")
        self.view.draw_cut(result, self.label(), value, fold, log, xi, curve=fit, envelope=envelope)

    def write_cut(self):
        result, _ = self.compute_cut()
        if result is None or not len(result["s"]):
            return
        filename = self.view.save_file_dialog("Write cut", "CSV files (*.csv)")
        if filename:
            self.model.write_cut(result, filename)
            self.update_complete(f"Wrote {filename}.")

    def save(self):
        if self.model.shown is None:
            return
        filename = self.view.save_file_dialog("Save correlations", "HDF5 files (*.h5)")
        if filename:
            self.model.save(filename)
            self.update_complete(f"Saved {filename}.")

    def write_csv(self):
        params = self.view.get_filter()
        if self.model.shown is None or params is None:
            return
        shells = self.model.shells(*params[:3])
        if shells is None:
            return
        filename = self.view.save_file_dialog("Write shells", "CSV files (*.csv)")
        if filename:
            self.model.write_shells(shells, filename)
            self.update_complete(f"Wrote {filename}.")
