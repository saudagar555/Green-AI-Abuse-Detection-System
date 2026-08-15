import plotly.graph_objects as go


def battery_health_gauge(value):

    fig = go.Figure(
        go.Indicator(

            mode="gauge+number",

            value=value,

            title={"text": "Battery Health (%)"},

            gauge={

                "axis": {"range": [0, 100]},

                "bar": {"color": "green"},

                "steps": [

                    {"range": [0, 50], "color": "red"},

                    {"range": [50, 70], "color": "orange"},

                    {"range": [70, 90], "color": "yellow"},

                    {"range": [90, 100], "color": "lightgreen"}

                ]
            }
        )
    )

    return fig

def abuse_gauge(score):

    fig = go.Figure(

        go.Indicator(

            mode="gauge+number",

            value=score,

            title={"text":"Charging Abuse"},

            gauge={

                "axis":{"range":[0,1]},

                "bar":{"color":"red"},

                "steps":[

                    {"range":[0,0.3],"color":"lightgreen"},

                    {"range":[0.3,0.6],"color":"yellow"},

                    {"range":[0.6,1],"color":"red"}

                ]

            }

        )

    )

    return fig