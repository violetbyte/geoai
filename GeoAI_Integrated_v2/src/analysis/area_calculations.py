import math

import numpy as np
from pyproj import CRS, Geod
from pyproj.exceptions import CRSError


HECTARES_PER_SQUARE_METRE = 10000.0
GEOGRAPHIC_TRANSFORM_TOLERANCE = 1e-12


def parse_area_crs(crs):

    if crs is None:
        raise ValueError("Raster CRS is missing.")

    try:
        parsed = CRS.from_user_input(crs)
    except (CRSError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid raster CRS: {crs!r}.") from error

    if not parsed.is_geographic and not parsed.is_projected:
        raise ValueError(
            "Unsupported CRS type for pixel area calculation."
        )

    return parsed


def _horizontal_axes(crs, coordinate_type):

    axes = list(crs.axis_info)

    if len(axes) != 2:
        raise ValueError(
            f"{coordinate_type} CRS must define two horizontal axes."
        )

    directions = [
        getattr(axis, "direction", None)
        for axis in axes
    ]
    if not all(isinstance(direction, str) for direction in directions):
        raise ValueError(
            f"{coordinate_type} CRS has unsupported horizontal axes."
        )

    longitude_or_x = [
        axis for axis in axes
        if axis.direction.lower() in {"east", "west"}
    ]
    latitude_or_y = [
        axis for axis in axes
        if axis.direction.lower() in {"north", "south"}
    ]

    if len(longitude_or_x) != 1 or len(latitude_or_y) != 1:
        raise ValueError(
            f"{coordinate_type} CRS has unsupported horizontal axes."
        )

    return longitude_or_x[0], latitude_or_y[0]


def _unit_conversion_factor(axis, unit_type):

    unit_name = getattr(axis, "unit_name", None)
    conversion_factor = getattr(
        axis,
        "unit_conversion_factor",
        None,
    )

    if not isinstance(unit_name, str) or not unit_name.strip():
        raise ValueError(
            f"CRS {unit_type} unit metadata is missing."
        )

    try:
        conversion_factor = float(conversion_factor)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Unsupported CRS {unit_type} unit: {unit_name!r}."
        ) from error

    if (
        not math.isfinite(conversion_factor)
        or conversion_factor <= 0
    ):
        raise ValueError(
            f"Unsupported CRS {unit_type} unit: {unit_name!r}."
        )

    return conversion_factor


def _projected_area_unit_factor(crs):

    x_axis, y_axis = _horizontal_axes(crs, "Projected")
    x_factor = _unit_conversion_factor(x_axis, "linear")
    y_factor = _unit_conversion_factor(y_axis, "linear")

    if not math.isclose(
        x_factor,
        y_factor,
        rel_tol=1e-12,
        abs_tol=0.0,
    ):
        raise ValueError(
            "Projected CRS horizontal axes use inconsistent linear units."
        )

    return x_factor * y_factor


def _geographic_context(crs):

    longitude_axis, latitude_axis = _horizontal_axes(
        crs,
        "Geographic",
    )
    longitude_factor = _unit_conversion_factor(
        longitude_axis,
        "angular",
    )
    latitude_factor = _unit_conversion_factor(
        latitude_axis,
        "angular",
    )

    ellipsoid = crs.ellipsoid
    semi_major = float(ellipsoid.semi_major_metre)
    semi_minor = float(ellipsoid.semi_minor_metre)

    if (
        not math.isfinite(semi_major)
        or not math.isfinite(semi_minor)
        or semi_major <= 0
        or semi_minor <= 0
    ):
        raise ValueError(
            "Geographic CRS does not define a supported ellipsoid."
        )

    geod = Geod(a=semi_major, b=semi_minor)

    longitude_sign = (
        1.0
        if longitude_axis.direction.lower() == "east"
        else -1.0
    )
    latitude_sign = (
        1.0
        if latitude_axis.direction.lower() == "north"
        else -1.0
    )

    radians_to_degrees = 180.0 / math.pi

    return (
        geod,
        longitude_sign * longitude_factor * radians_to_degrees,
        latitude_sign * latitude_factor * radians_to_degrees,
    )


def _validate_transform(transform):

    coefficients = (
        transform.a,
        transform.b,
        transform.c,
        transform.d,
        transform.e,
        transform.f,
    )

    if not all(math.isfinite(value) for value in coefficients):
        raise ValueError(
            "Raster affine transform contains non-finite values."
        )

    determinant = (
        transform.a * transform.e
        - transform.b * transform.d
    )

    if not math.isfinite(determinant) or determinant == 0:
        raise ValueError(
            "Raster affine transform has zero or invalid pixel area."
        )

    return determinant


def validate_area_grid(transform, width, height, crs):

    parsed_crs = parse_area_crs(crs)

    if width <= 0 or height <= 0:
        raise ValueError(
            "Raster dimensions must be positive for area calculation."
        )

    _validate_transform(transform)

    if parsed_crs.is_projected:
        _projected_area_unit_factor(parsed_crs)
        return parsed_crs

    if (
        abs(transform.b) > GEOGRAPHIC_TRANSFORM_TOLERANCE
        or abs(transform.d) > GEOGRAPHIC_TRANSFORM_TOLERANCE
    ):
        raise ValueError(
            "Rotated or skewed geographic rasters are not supported "
            "for row-based area calculation."
        )

    if (
        transform.a <= GEOGRAPHIC_TRANSFORM_TOLERANCE
        or transform.e >= -GEOGRAPHIC_TRANSFORM_TOLERANCE
    ):
        raise ValueError(
            "Expected a north-up geographic raster with positive "
            "x resolution and negative y resolution."
        )

    _, _, latitude_to_degrees = _geographic_context(parsed_crs)
    latitude_bounds = (
        transform.f * latitude_to_degrees,
        (transform.f + height * transform.e)
        * latitude_to_degrees,
    )

    if (
        not all(math.isfinite(value) for value in latitude_bounds)
        or min(latitude_bounds) < -90.0
        or max(latitude_bounds) > 90.0
    ):
        raise ValueError(
            "Raster latitude bounds exceed valid geographic limits."
        )

    return parsed_crs


def row_pixel_areas(transform, height, crs, width=1):

    parsed_crs = validate_area_grid(
        transform,
        width,
        height,
        crs,
    )

    if parsed_crs.is_projected:
        determinant = _validate_transform(transform)
        area_hectares = (
            abs(determinant)
            * _projected_area_unit_factor(parsed_crs)
            / HECTARES_PER_SQUARE_METRE
        )

        return np.full(
            height,
            area_hectares,
            dtype=np.float64,
        )

    geod, longitude_to_degrees, latitude_to_degrees = (
        _geographic_context(parsed_crs)
    )
    areas = np.empty(height, dtype=np.float64)

    for row in range(height):
        corners = [
            transform @ (0, row),
            transform @ (1, row),
            transform @ (1, row + 1),
            transform @ (0, row + 1),
        ]

        longitudes = [
            point[0] * longitude_to_degrees
            for point in corners
        ]
        latitudes = [
            point[1] * latitude_to_degrees
            for point in corners
        ]

        area, _ = geod.polygon_area_perimeter(
            longitudes,
            latitudes,
        )
        areas[row] = abs(area) / HECTARES_PER_SQUARE_METRE

    return areas


def pixel_area_hectares(transform, row, crs):

    if row < 0:
        raise ValueError("Raster row cannot be negative.")

    return row_pixel_areas(
        transform,
        row + 1,
        crs,
    )[row]
