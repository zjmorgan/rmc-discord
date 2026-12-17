"""Data application presenter."""


from rmc_discord.gui.presenters.base_presenter import BasePresenter


class DataPresenter(BasePresenter):
    def __init__(self, view, model):
        super().__init__(view, model)
        self.view.connect_browse(self.browse)
        self.view.connect_load(self.load)
        self.view.connect_sample(self.sample)
        self.view.connect_slice(self.update_slice)
        self.view.connect_cut(self.update_cut)
        self.view.connect_cut_csv(self.write_cut)
        self.view.connect_view(self.update_view)
        self.view.connect_twins(self.update_twins)
        self.view.connect_symmetry(self.update_group)
        self.model.session.crystal_changed.connect(self.update_twins)
        self._symmetry_rows = []
        self._updating = False  # re-entrancy guard of the symmetry and twin tables

    def browse(self, key):
        filename = self.view.nxs_file_dialog()
        if filename:
            self.view.set_file(key, filename)

    def load(self):
        data, norm, subtract, subtract_norm = self.view.get_files()
        if not data:
            return self.update_status("Choose a data file.")
        self.update_processing("Loading data.", 5)
        self.run_task(self.model.load, self.load_complete, data, norm, subtract, subtract_norm,
                      self.view.get_background_mode(), self.view.get_background_scale())

    def load_complete(self, loaded):
        self.model.set_loaded(loaded)
        self.model.masked = None
        info = self.model.info()
        names = self.model.axis_names() if self.model.crystal is not None else ["u₁", "u₂", "u₃"]
        ranges = ", ".join(f"{n} [{lo:.2f}, {hi:.2f}]" for n, (lo, hi) in zip(names, info["ranges"]))
        lattice = ""
        if info["lattice"] is not None:
            lattice = " Data lattice: " + ", ".join(f"{v:.4f}" for v in info["lattice"]) + "."
        background = f" Background: {loaded['background']}." if loaded.get("background") else ""
        self.view.set_data_info(f"Grid {' × '.join(map(str, info['shape']))}; {ranges}; "
                                f"{100 * info['measured']:.0f}% measured.{lattice}{background}")
        self.update_complete(loaded.get("warning") or "Data loaded!")
        self.view.set_plane_names(names)
        self.update_slice()
        self.update_cut()
        self.view.reset_view()

    # symmetry and twins

    def update_twins(self):
        """Twin rows changed (or a new structure): rebuild the operator table, valid operators checked."""
        if self._updating:
            return
        self._updating = True
        try:
            self._update_twins()
        finally:
            self._updating = False

    def _update_twins(self):
        rows = self.view.get_twin_rows()
        self.view.set_twin_forms(self.model.twin_forms(rows))
        try:
            twins = self.model.parse_twins(rows)
        except ValueError as error:
            self.view.set_main_fraction(None)
            self.view.set_twin_condition(f"{error}", error=True)
            self.view.set_group_info(str(error), f"Twins: {error}")
            return
        self.view.set_main_fraction(twins[0][1])
        self.view.set_twin_condition(self.model.fraction_condition(twins))
        self._symmetry_rows = self.model.symmetry_rows(twins)
        self.view.set_symmetry(self._symmetry_rows)
        self._update_group()

    def update_group(self):
        if self._updating:
            return
        self._updating = True
        try:
            self._update_group()
        finally:
            self._updating = False

    def _update_group(self):
        rows = self._symmetry_rows
        if not rows:
            self.view.set_group_info("", "Load a CIF for the symmetry operators.")
            return
        checks = self.view.get_symmetry_checks()
        group, invalid = self.model.merging_group(rows, checks)
        n_twins = len(self.view.get_twin_rows())
        text = f"{len(group)} operators merge bins (the group of the {sum(checks)} checked)."
        if len(group) > sum(checks):
            text += " Products of the checked operators are included."
        if invalid:
            text += f" Warning: {invalid} of them are not symmetries of the twinned data."
        domains = "1 domain" if n_twins == 1 else f"{n_twins} twin domains"
        self.view.set_group_info(text, f"Symmetry: {len(group)} of {len(rows)} operators, {domains} "
                                       "(Symmetry && Twins tab).".replace("&&", "&"))

    def symmetry_and_twins(self):
        """``(symmetry rotations, twins)`` for sampling; ``ValueError`` for unreadable twin rows."""
        twins = self.model.parse_twins(self.view.get_twin_rows())
        if not self._symmetry_rows:
            self.update_twins()
        checks = self.view.get_symmetry_checks()
        symmetry = [r["R"] for r, on in zip(self._symmetry_rows, checks) if on]
        return symmetry, twins

    def sample(self):
        if self.model.display is None:
            return self.update_status("Load data first.")
        if self.model.session.structure is None:
            return self.update_status("Load a CIF first (Structure).")
        try:
            params = self.view.get_sampling()
            symmetry, twins = self.symmetry_and_twins()
            fences = self.view.get_fences()
            rods = self.view.get_rods()
            strong = self.view.get_strong()
            h_max = self.view.get_h_max()
        except ValueError as error:  # unreadable excluded planes or twin domains
            return self.update_status(str(error))
        if params is None:
            return self.update_invalid()
        self.update_processing("Sampling.", 5)
        self.run_task(self.model.sample, self.sample_complete, *params, symmetry, twins, 0, fences, rods, strong,
                      h_max)

    def sample_complete(self, result):
        sample, summary = result
        self.model.masked = summary["masked"]
        self.model.session.set_sample(self.model.display, sample, counts=summary.get("poisson"))
        self.view.set_sample_info(
            f"{summary['points']:,} observations ({summary['held']:,} held out) from {summary['bins']:,} measured "
            f"bins ({summary['bragg']:,} near Bragg peaks, {summary['rings']:,} on powder rings, "
            f"{summary.get('planes', 0):,} on excluded planes, "
            + (f"{summary['rods']:,} on excluded rods, " if summary.get("rods") else "")
            + (f"{summary['strong']:,} near the strongest peaks, " if summary.get("strong") else "")
            + f"rest outside |Q| "
            f"or merged by {summary.get('symmetry') or 'the'} symmetry operators"
            + (f"; Bragg peaks of {summary['domains']} twin domains masked, fractions "
               + " + ".join(f"{f:.3g}" for f in summary["fractions"]) + " = 1"
               if summary.get("domains", 1) > 1 else "")
            + "). Check \"Show Masked Points\" on the Slice tab to see the masks."
            + (f" Counts {summary['counts']} (median {summary['counts_info']['median']:.0f} per observation): "
               "Poisson fits are available"
               + (", with the measured background profiled bin by bin." if (summary.get("poisson") or {}).get("Nb")
                  is not None else ".")
               if summary.get("counts") else
               " No counts and exposure (errors not equal to the counts, a background already normalized, or "
               "estimated errors): Gaussian fits only.")
        )
        if self.view.get_view()[0] == "planes":  # show what was sampled (drawn by update_slice)
            self.view.show_combo.blockSignals(True)
            self.view.show_combo.setCurrentIndex(1)
            self.view.show_combo.blockSignals(False)
        self.update_slice()
        warning = self.model.lattice_mismatch()
        if warning:
            self.view.set_sample_info(self.view.sample_info.text() + " " + warning)
            return self.update_status(warning)
        self.update_complete(f"{len(sample):,} observations!")

    def update_slice(self, *args):
        if self.model.display is None or self.model.crystal is None:
            return
        params = self.view.get_slice()
        if params is None:
            return
        normal, value, thickness = params
        image, ea, eb, axes, transform = self.model.slice(normal, value, thickness)
        names = self.model.axis_names()
        points = None
        if self.view.get_slice_style()[3]:
            points = self.model.sample_points_in_slice(normal, value, thickness)
        masked = self.model.masked_points_in_slice(normal, value, thickness) if self.view.show_masked() else None
        title = f"{names[normal]} = {value:g} ± {thickness / 2:g}"
        self.view.draw_slice(image, ea, eb, transform, [names[a] for a in axes], title, points, masked)
        self.update_view()

    def compute_cut(self):
        if self.model.display is None or self.model.crystal is None:
            return None
        params = self.view.get_cut()
        if params is None:
            return None
        origin, direction, radius, step, t_range = params
        return self.model.cut(origin, direction, radius, step, t_range)

    def update_cut(self, *args):
        if self.model.display is None or self.model.crystal is None:
            return
        try:
            cut = self.compute_cut()
        except ValueError as e:
            return self.update_status(str(e))
        if self.view.get_cut() is None:
            return self.update_status("Check the cut: origin, a nonzero direction and a radius.")
        self.view.draw_cut(cut)

    def write_cut(self):
        cut = self.compute_cut()
        if cut is None:
            return self.update_status("No cut to write.")
        filename = self.view.save_file_dialog("Write cut", "CSV files (*.csv)")
        if filename:
            self.model.write_cut(cut, filename)
            self.update_complete(f"Wrote {filename}.")

    def update_view(self, *args):
        """The 3-D view: planes of the volume, or the observations (and masks) once sampled."""
        if self.model.display is None or self.model.crystal is None:
            return
        mode, color, size, max_points = self.view.get_view()
        if mode != "planes" and self.model.session.sample is not None:
            self.view.draw_cloud(self.model.cloud(mode == "masks", color, max_points), size)
            return
        positions = self.view.get_planes()
        if positions is not None:
            self.view.draw_planes(self.model.planes(positions))
