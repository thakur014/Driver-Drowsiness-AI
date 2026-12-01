/* =========================================================
   RISK TIMELINE
========================================================= */

document.addEventListener("DOMContentLoaded", function () {

    const canvas = document.getElementById("riskTimelineChart");

    if (!canvas) {
        return;
    }


    const dataElement = document.getElementById(
        "risk-timeline-data"
    );

    if (!dataElement) {
        return;
    }


    const timeline = JSON.parse(
        dataElement.textContent
    );


    if (!timeline.length) {
        return;
    }


    const labels = timeline.map((item, index) => {

        const date = new Date(
            item.timestamp
        );

        if (isNaN(date.getTime())) {
            return `Sample ${index + 1}`;
        }

        return date.toLocaleTimeString(
            [],
            {
                hour: "2-digit",
                minute: "2-digit",
                second: "2-digit"
            }
        );

    });


    const riskValues = timeline.map(
        item => Number(item.risk_score) || 0
    );


    new Chart(canvas, {

        type: "line",

        data: {

            labels: labels,

            datasets: [

                {
                    label: "Risk Score",

                    data: riskValues,

                    borderWidth: 2,

                    tension: 0.35,

                    fill: true,

                    pointRadius: 2,

                    pointHoverRadius: 5,

                    borderColor: "#00e5ff",

                    backgroundColor:
                        "rgba(0, 229, 255, 0.08)"
                }

            ]

        },


        options: {

            responsive: true,

            maintainAspectRatio: false,

            interaction: {

                intersect: false,

                mode: "index"

            },


            plugins: {

                legend: {
                    display: false
                },

                tooltip: {

                    callbacks: {

                        label: function (context) {

                            return (
                                " Risk: " +
                                context.parsed.y +
                                "/100"
                            );

                        }

                    }

                }

            },


            scales: {

                x: {

                    grid: {
                        display: false
                    },

                    ticks: {

                        color: "#596575",

                        maxTicksLimit: 8,

                        font: {
                            size: 9
                        }

                    }

                },


                y: {

                    min: 0,

                    max: 100,

                    ticks: {

                        stepSize: 20,

                        color: "#596575",

                        font: {
                            size: 9
                        }

                    },

                    grid: {

                        color:
                            "rgba(255,255,255,0.05)"

                    }

                }

            }

        }

    });

});