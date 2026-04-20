from __future__ import annotations

import pygetwindow as gw


def main() -> None:
    active = gw.getActiveWindow()
    active_title = active.title.strip() if active and active.title else "<none>"
    print(f"Active window: {active_title}")
    print()
    print("Open window titles:")

    titles = sorted(
        {
            title.strip()
            for title in gw.getAllTitles()
            if title and title.strip()
        }
    )

    for title in titles:
        print(f"- {title}")


if __name__ == "__main__":
    main()
