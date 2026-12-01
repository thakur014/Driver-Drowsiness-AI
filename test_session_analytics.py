from storage.session_analytics import SessionAnalytics, print_summary

analytics = SessionAnalytics()
session_ids = analytics.get_session_ids()

if not session_ids:
    print("NO SESSIONS FOUND")
else:
    print("ANALYTICS TEST PASSED")
    print("Available sessions:", session_ids)

    summary = analytics.get_session_summary(session_ids[0])

    if summary is None:
        print("ERROR: Could not build session summary.")
    else:
        print_summary(summary)
