
from pathlib import Path
import rasterio

DATASET_DIR = Path(r"C:\EVS\data\raw")

def inspect_dataset():

    if not DATASET_DIR.exists():
        print("Dataset directory not found:", DATASET_DIR)
        return

    raster_files = [
        f for f in DATASET_DIR.rglob("*")
        if f.is_file()
        and f.suffix.lower() in [".tif", ".tiff", ".jp2"]
    ]

    print("\nSENTINEL-2 DATASET REPORT")
    print("=" * 60)
    print("Total raster files:", len(raster_files))

    for file in sorted(raster_files):

        print("\nScene:", file.parent.name)
        print("File:", file.name)

        try:
            with rasterio.open(file) as ds:

                print("Dimensions:", ds.width, "x", ds.height)
                print("Bands:", ds.count)
                print("CRS:", ds.crs)
                print("Resolution:", ds.res)
                print("Data type:", ds.dtypes)
                print("Bounds:", ds.bounds)
                print("NoData:", ds.nodata)
                print("Metadata:", ds.tags())

        except Exception as error:
            print("Inspection error:", error)

    print("\nINSPECTION COMPLETED")

if __name__ == "__main__":
    inspect_dataset()
