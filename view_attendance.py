from datetime import datetime

from database.db import get_today_attendance


def main():

    today = datetime.now().strftime(
        "%Y-%m-%d"
    )

    records = get_today_attendance(
        today
    )

    print("\nTODAY'S ATTENDANCE")
    print("-" * 50)

    if not records:

        print("No attendance records found.")

        return


    for record in records:

        print(
            f"""
Name: {record["name"]}
Roll Number: {record["roll_number"]}
Date: {record["date"]}
Time: {record["time"]}
Status: {record["status"]}

"""
        )


if __name__ == "__main__":
    main()