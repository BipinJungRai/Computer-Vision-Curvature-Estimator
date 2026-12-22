def convert_curvature_to_meters(curvatures, camera_height_m, focal_length_mm, sensor_width_mm, image_width_px):
    """
    Converts curvature values from pixels^-1 to meters^-1 using the pinhole camera model.

    Args:
        curvatures (list of float): Curvature values in pixels^-1.
        camera_height_m (float): Distance from the camera to the object, in meters.
        focal_length_mm (float): Focal length in millimeters.
        sensor_width_mm (float): Sensor width in millimeters, of the same kind as the focal
                                 length (both real, or both 35mm-equivalent).
        image_width_px (int): Number of pixels across the width of the sensor. This is the
                              full image, not a cropped region of it.

    Returns:
        tuple: (curvature values in meters^-1, pixels_per_meter)
    """
    if min(camera_height_m, focal_length_mm, sensor_width_mm, image_width_px) <= 0:
        raise ValueError("Camera height, focal length, sensor width and image width must be positive.")

    # Width of the scene that the sensor sees, in meters
    scene_width_m = sensor_width_mm * camera_height_m / focal_length_mm
    pixels_per_meter = image_width_px / scene_width_m
    # A radius of R pixels is R / pixels_per_meter meters, so 1/R is multiplied
    curvatures_meters = [curv * pixels_per_meter for curv in curvatures]
    return curvatures_meters, pixels_per_meter

# TODO: TEST in labs
