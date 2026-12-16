"""Offline tests for the all-races calendar parser."""
from import_all_races import calendar_races


def main():
    sample = {
        "tracks": [
            {
                "id": 33, "name": "Solvalla", "countryCode": "SE", "sport": "trot",
                "races": [{"id": "2026-12-12_33_1", "number": 1, "status": "results"}],
            },
            {
                "id": 44, "name": "Bjerke", "countryCode": "NO", "sport": "trot",
                "races": [{"id": "2026-12-12_44_1", "number": 1}],
            },
            {
                "id": 55, "name": "Täby", "countryCode": "SE", "sport": "gallop",
                "races": [{"id": "2026-12-12_55_1", "number": 1}],
            },
        ]
    }
    races = list(calendar_races(sample))
    assert len(races) == 3, races
    assert races[0]["id"] == "2026-12-12_33_1"
    assert races[0]["country"] == "SE" and races[0]["sport"] == "trot"
    assert len({race["id"] for race in races}) == 3
    print("OK: kalenderparser hittar lopp och bevarar land/sport-filter.")


if __name__ == "__main__":
    main()
