"""Fusion 360 Design API actions driven by gesture events.

All functions here MUST be called on Fusion's main thread (from the custom-event
handler), never from the socket thread -- the Fusion API is not thread-safe and
mutating the document off-thread crashes Fusion.

Two capabilities:

  * ``apply_zoom`` -- dollies the active viewport camera in/out by scaling the
    camera's eye->target distance. This uses the public ``Camera`` API and works
    in every design, independent of what is selected.

  * ``ExplodeController`` -- a lightweight "explode view". Fusion's Python API
    does not expose the native Animation/Exploded-view feature, so we implement
    explode by translating each top-level occurrence radially outward from the
    assembly center via its ``transform2``/``transform`` matrix, and reassemble
    by restoring the saved identity transforms. This is the documented, robust
    way to get explode-like behavior from the Design API.
"""

import adsk.core
import adsk.fusion

import config


def _active_viewport(app):
    vp = app.activeViewport
    return vp


def apply_zoom(app, delta):
    """Dolly the camera. ``delta`` > 0 zooms in, < 0 zooms out.

    Implemented by scaling the eye position toward/away from the target along the
    view direction. A positive delta shortens the eye->target distance (zoom in).
    """
    vp = _active_viewport(app)
    if not vp:
        return
    cam = vp.camera
    eye = cam.eye
    target = cam.target

    # Vector from target to eye (the view distance direction).
    vx = eye.x - target.x
    vy = eye.y - target.y
    vz = eye.z - target.z

    # Scale factor: delta>0 -> factor<1 -> eye moves closer -> zoom in.
    factor = pow(2.0, -delta * config.ZOOM_SENSITIVITY)
    new_eye = adsk.core.Point3D.create(
        target.x + vx * factor,
        target.y + vy * factor,
        target.z + vz * factor,
    )
    cam.eye = new_eye
    cam.isSmoothTransition = False
    vp.camera = cam  # assigning back is what applies the change
    vp.refresh()


class ExplodeController:
    """Manages explode/reassemble state for the active design's root assembly."""

    def __init__(self):
        # Maps occurrence.fullPathName -> original Matrix3D (as a flat list) so
        # reassemble restores the exact prior transform.
        self._saved = {}
        self._exploded = False

    @property
    def is_exploded(self):
        return self._exploded

    def _root_occurrences(self, design):
        root = design.rootComponent
        return list(root.occurrences)

    def _assembly_center_and_size(self, design):
        """Return (center Point3D, size float) from the root bounding box."""
        bb = design.rootComponent.boundingBox
        mn, mx = bb.minPoint, bb.maxPoint
        cx = (mn.x + mx.x) / 2.0
        cy = (mn.y + mx.y) / 2.0
        cz = (mn.z + mx.z) / 2.0
        size = max(mx.x - mn.x, mx.y - mn.y, mx.z - mn.z, 1.0)
        return adsk.core.Point3D.create(cx, cy, cz), size

    def explode(self, app):
        """Move each top-level occurrence radially outward from the center."""
        design = adsk.fusion.Design.cast(app.activeProduct)
        if not design:
            return
        if self._exploded:
            return
        center, size = self._assembly_center_and_size(design)
        offset = size * config.EXPLODE_FACTOR

        for occ in self._root_occurrences(design):
            if not occ.isValid:
                continue
            key = occ.fullPathName
            m = occ.transform2 if hasattr(occ, "transform2") else occ.transform
            # Save the original transform once.
            self._saved[key] = m.asArray()

            # Direction from assembly center to this occurrence's origin.
            oc = self._occ_center(occ)
            dx, dy, dz = oc.x - center.x, oc.y - center.y, oc.z - center.z
            length = max((dx * dx + dy * dy + dz * dz) ** 0.5, 1e-6)
            ux, uy, uz = dx / length, dy / length, dz / length

            translation = adsk.core.Vector3D.create(ux * offset, uy * offset, uz * offset)
            new_m = adsk.core.Matrix3D.create()
            new_m.setWithArray(m.asArray())
            new_m.translation = adsk.core.Vector3D.create(
                m.translation.x + translation.x,
                m.translation.y + translation.y,
                m.translation.z + translation.z,
            )
            self._set_transform(occ, new_m)

        design.snapshots.add() if design.snapshots.hasPendingSnapshot else None
        self._exploded = True
        app.activeViewport.refresh()

    def assemble(self, app):
        """Restore saved transforms, collapsing the explode."""
        design = adsk.fusion.Design.cast(app.activeProduct)
        if not design or not self._exploded:
            return
        for occ in self._root_occurrences(design):
            key = occ.fullPathName
            if key not in self._saved:
                continue
            m = adsk.core.Matrix3D.create()
            m.setWithArray(self._saved[key])
            self._set_transform(occ, m)
        design.snapshots.add() if design.snapshots.hasPendingSnapshot else None
        self._saved.clear()
        self._exploded = False
        app.activeViewport.refresh()

    def toggle(self, app):
        if self._exploded:
            self.assemble(app)
        else:
            self.explode(app)

    # -- helpers -------------------------------------------------------------
    @staticmethod
    def _occ_center(occ):
        bb = occ.boundingBox
        mn, mx = bb.minPoint, bb.maxPoint
        return adsk.core.Point3D.create(
            (mn.x + mx.x) / 2.0, (mn.y + mx.y) / 2.0, (mn.z + mx.z) / 2.0
        )

    @staticmethod
    def _set_transform(occ, matrix):
        # transform2 is the modern, undo-friendly setter (Fusion 2.0.x+); fall
        # back to transform on older builds.
        try:
            occ.transform2 = matrix
        except (AttributeError, RuntimeError):
            occ.transform = matrix
