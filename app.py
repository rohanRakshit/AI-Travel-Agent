import streamlit as st
import json
import os
import requests
import re
from datetime import datetime
from dotenv import load_dotenv
from langchain_core.tools import Tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from pydantic import BaseModel, Field
from typing import List, Optional

# Load environment variables
load_dotenv()

# Page Config
st.set_page_config(page_title="AI Travel Planner", layout="wide", page_icon="✈️")

# Title
st.title("✈️ AI Travel Planner")
st.markdown("Plan your perfect trip with AI powered by Gemini.")

# --- Data Loading ---
# Ensure we use the absolute path relative to this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "travel agent", "data")

@st.cache_data
def load_data():
    try:
        # Helper to load safely
        def load_json(filename):
            path = os.path.join(DATA_PATH, filename)
            if os.path.exists(path):
                with open(path, 'r') as f:
                    return json.load(f)
            else:
                # Fallback or debug info
                print(f"File not found: {path}")
                return []
            return []

        flights = load_json('flights.json')
        hotels = load_json('hotels.json')
        places = load_json('places.json')
        return flights, hotels, places
    except Exception as e:
        st.error(f"Error loading data from {DATA_PATH}: {e}")
        return [], [], []

flights_data, hotels_data, places_data = load_data()

# --- Tool Functions ---

def search_flights(source: str, destination: str = ""):
    matching_flights = []
    # Normalize inputs
    source = source.strip()
    destination = destination.strip()
    
    if destination == "":
        for f in flights_data:
            if f.get('from', '').lower() == source.lower():
                matching_flights.append(f)
    else:
        for f in flights_data:
            if f.get('from', '').lower() == source.lower() and f.get('to', '').lower() == destination.lower():
                matching_flights.append(f)

    if not matching_flights:
        return "No flights found for the given route."
    
    if len(matching_flights) == 1:
        return matching_flights
    
    # Return cheapest and fastest
    cheapest = min(matching_flights, key=lambda x: x.get('price', float('inf')))
    
    def calculate_duration(flight_item):
        try:
            departure = datetime.fromisoformat(flight_item['departure_time'])
            arrival = datetime.fromisoformat(flight_item['arrival_time'])
            return arrival - departure
        except:
            return datetime.max - datetime.min
    
    fastest = min(matching_flights, key=calculate_duration)
    
    # Dedup if cheapest is same as fastest
    if cheapest == fastest:
        return [cheapest]
    return [cheapest, fastest]

def search_flights_wrapper(input_str: str):
    try:
        # Clean up input in case the agent passes extra quotes
        input_str = input_str.replace("'", "").replace('"', "")
        parts = [p.strip() for p in input_str.split(',')]
        
        if len(parts) >= 2:
            # If second part is empty string, treat as search by source only
            if not parts[1]:
                return search_flights(parts[0])
            return search_flights(parts[0], parts[1])
        elif len(parts) == 1:
            return search_flights(parts[0])
        else:
            return "Invalid input format. Use 'source, destination' or 'source'."
    except Exception as e:
        return f"Error: {e}"

def search_hotels(city: str, star_mini: int = 1, min_price: int = 0):
    matching_hotels = []
    for i in hotels_data:
        if i.get('city', '').lower() == city.lower() and \
           int(i.get('stars', 0)) >= star_mini and \
           int(i.get('price_per_night', 0)) >= min_price:
            matching_hotels.append(i)
    
    matching_hotels.sort(key=lambda x: x.get('price_per_night', 0))
    return matching_hotels

def search_hotels_wrapper(input_str: str):
    try:
        parts = [p.strip() for p in input_str.split(',')]
        city = parts[0]
        star_mini = 1
        min_price = 0
        
        if len(parts) > 1:
            try:
                star_mini = int(parts[1])
            except ValueError:
                pass # Use default 1
        
        if len(parts) > 2:
            try:
                min_price = int(parts[2])
            except ValueError:
                pass # Use default 0

        return search_hotels(city, star_mini, min_price)
    except Exception as e:
        return f"Error searching hotels: {str(e)}. Use 'city, stars, min_price'."

def visiting_location(city: str):
    destination = []
    for v in places_data:
        if v.get('city', '').lower() == city.lower():
            destination.append(v)
    destination.sort(reverse=True, key=lambda x: x.get('rating', 0))
    return destination

def get_weather_forecast(city: str, start_date: str, end_date: str):
    try:
        geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1&language=en&format=json"
        geo_response = requests.get(geo_url).json()
        if 'results' not in geo_response or not geo_response['results']:
            return f"Could not find coordinates for {city}."
        
        location = geo_response['results'][0]
        lat = location['latitude']
        lon = location['longitude']
        
        weather_url = (
            f"https://api.open-meteo.com/v1/forecast?"
            f"latitude={lat}&longitude={lon}&"
            f"daily=temperature_2m_max&timezone=auto&"
            f"start_date={start_date}&end_date={end_date}"
        )
        
        weather_response = requests.get(weather_url).json()
        if 'error' in weather_response:
            return f"API Error: {weather_response.get('reason', 'Unknown')}"
        
        daily = weather_response.get('daily', {})
        if not daily or 'time' not in daily:
            return f"No weather data found for {city}."
            
        times = daily['time']
        temps = daily['temperature_2m_max']
        
        output = f"Weather forecast for {city}:\n"
        for d, t in zip(times, temps):
            output += f"- {d}: Max Temp {t}°C\n"
        return output
    except Exception as e:
        return f"Error fetching weather: {e}"

def weather_tool_wrapper(input_str: str):
    try:
        parts = [p.strip() for p in input_str.split(',')]
        if len(parts) != 3:
            return "Invalid format. Use 'City, Start_Date, End_Date'."
        return get_weather_forecast(parts[0], parts[1], parts[2])
    except Exception as e:
        return f"Error: {e}"

def total_cost(fl, ht, num_days, expense=3000):
    return (2 * fl) + (ht * num_days) + (expense * num_days)

def cost_wrapper(val: str):
    try:
        parts = val.split(',')
        l = [float(i.strip()) for i in parts]
        return total_cost(*l)
    except Exception:
        return "Error calculating cost."

# --- LangChain Setup ---

tools = [
    Tool(
        name='Flight_Search_Tool',
        func=search_flights_wrapper,
        description="Find flights. Input: 'source, destination' (destination optional)."
    ),
    Tool(
        name='Hotel_Recommendation_Tool',
        func=search_hotels_wrapper,
        description="Find hotels. Input: 'city, stars, min_price' (last 2 optional). Example: 'Mumbai, 4, 3000'"
    ),
    Tool(
        name='Location_suggestor_tool',
        func=visiting_location,
        description="Popular locations in a city. Input: 'city'."
    ),
    Tool(
        name='Weather_Forecast_Tool',
        func=weather_tool_wrapper,
        description="Weather forecast. Input: 'City, Start_Date, End_Date' (YYYY-MM-DD)."
    ),
    Tool(
        name='Cost_Estimator_Tool',
        func=cost_wrapper,
        description="Estimate budget. Input: 'flight_price, hotel_price, num_days, daily_expense'."
    )
]

# Pydantic Models
class FlightDetails(BaseModel):
    flight_id: Optional[str] = Field(None , description = 'The id of the selected flight')    
    airline: Optional[str] = Field(None, description="Airline name")
    origin: Optional[str] = Field(None, description="Origin city")
    destination: Optional[str] = Field(None, description="Destination city")
    departure_time: Optional[str] = Field(None, description="Departure time")
    arrival_time: Optional[str] = Field(None, description="Arrival time")
    price: Optional[str] = Field(None, description="Price")
    message: Optional[str] = Field(None, description="Status message")

class HotelDetails(BaseModel):
    name: Optional[str] = Field(None, description="Hotel name")
    stars: Optional[str] = Field(None, description="Star rating")
    price_per_night: Optional[float] = Field(None, description="Price per night")
    city: Optional[str] = Field(None, description="City where the hotel is located")
    amenities: Optional[List[str]] = Field(None, description="Amenities")
    message: Optional[str] = Field(None, description="Status message")

class DailyPlan(BaseModel):
    day: int = Field(..., description="Day number")
    date: str = Field(..., description="Date (YYYY-MM-DD)")
    activities: List[str] = Field(..., description="Activities")
    weather_forecast: str = Field(..., description="Weather")

class TravelItinerary(BaseModel):
    trip_summary: str = Field(..., description="Trip summary")
    flight_option: FlightDetails = Field(..., description="Flight details")
    hotel_recommendation: HotelDetails = Field(..., description="Hotel details")
    day_wise_itinerary: List[DailyPlan] = Field(..., description="Day-wise itinerary")
    budget_breakdown: str = Field(..., description="Budget breakdown")
    reasoning: Optional[str] = Field(None, description="Agent's reasoning")

@st.cache_resource
def get_agent():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None
    
    # Using gemini-1.5-flash as a safe default for tool calling capabilities
    llm = ChatGoogleGenerativeAI(
        model='gemini-2.5-flash-lite',
        temperature=0,
        google_api_key=api_key
    )
    
    # Generate schema string and escape it
    schema_str = json.dumps(TravelItinerary.model_json_schema(), indent=2)
    # Double escape braces so they survive the f-string formatting
    escaped_schema = schema_str.replace("{", "{{").replace("}", "}}")
    
    # We construct the prompt string manually with the escaped schema injected
    prompt_string = f"""
    You are a helpful travel assistant. Create a personalized itinerary based on user queries.
    
    Tools available:
    - Flight Search: 'source, destination'
    - Hotel Recommendation: 'city, stars, min_price'. IMPORTANT: If the user provides a minimum hotel price, pass it as the 3rd argument (e.g., 'City, 4, 3000'). Defaults are stars=1, min_price=0.
    - Popular Location: 'city'
    - Weather Forecast: 'city, start_date, end_date'. Use this to get weather for the entire trip.
    - Cost Estimator: 'flight_price, hotel_price, num_days'
    
    Instructions:
    1. Use tools to gather info FIRST.
    2. Call Weather Forecast for the full trip dates.
    3. Construct a day-by-day itinerary. Map the specific date's weather from the tool output to the 'weather_forecast' field in each day's plan.
    4. Estimate costs.
    5. Return the final answer strictly in JSON format conforming to the schema below. 
    
    JSON Schema:
    {escaped_schema}
    
    REQUIRED KEYS in JSON: trip_summary, flight_option, hotel_recommendation, day_wise_itinerary, budget_breakdown, reasoning. 
    
    IMPORTANT: Output ONLY the valid JSON string. Do not use markdown code blocks (```json). Do not add any conversational text before or after the JSON.
    """
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", prompt_string),
        MessagesPlaceholder(variable_name='chat_history'),
        ("user", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])
    
    agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True)

# --- UI Interaction ---

with st.sidebar:
    st.header("Trip Details")
    api_key_input = st.text_input("Gemini API Key (Optional if in .env)", type="password")
    if api_key_input:
        os.environ["GEMINI_API_KEY"] = api_key_input
        
    origin = st.text_input("Origin City", "Mumbai")
    destination = st.text_input("Destination City", "Jaipur")
    start_date = st.date_input("Start Date", datetime.today())
    end_date = st.date_input("End Date", datetime.today())
    hotel_stars = st.slider("Min Hotel Stars", 1, 5, 4)
    min_hotel_price = st.number_input("Min Hotel Price (per night)", min_value=0, value=0, step=500)
    submit = st.button("Plan My Trip")

if submit:
    if not os.getenv("GEMINI_API_KEY"):
        st.error("Please provide a Gemini API Key.")
    elif not origin or not destination:
        st.error("Please enter both origin and destination.")
    else:
        with st.spinner("Consulting the Travel Agent... (This may take a moment)"):
            agent_executor = get_agent()
            if agent_executor:
                query = (
                    f"I want to plan a trip from {origin} to {destination} "
                    f"starting {start_date} and ending {end_date}. "
                    f"I am looking for a {hotel_stars}-star hotel with a minimum price of {min_hotel_price} per night."
                )
                
                try:
                    response = agent_executor.invoke({
                        "input": query,
                        "chat_history": []
                    })
                    
                    output_content = response['output']
                    
                    # Robust JSON extraction
                    try:
                        # Extract string if it's a list (some agents return list of content blocks)
                        if isinstance(output_content, list):
                             # Look for the first element that has text, or join them
                            text_content = ""
                            for item in output_content:
                                if isinstance(item, dict) and 'text' in item:
                                    text_content += item['text']
                                elif isinstance(item, str):
                                    text_content += item
                            output_text = text_content
                        else:
                            output_text = str(output_content)

                        # Clean up markdown code blocks if present
                        clean_text = output_text.strip()
                        # Remove ```json and ``` wrapping
                        clean_text = re.sub(r"^```json\s*", "", clean_text, flags=re.MULTILINE)
                        clean_text = re.sub(r"^```\s*", "", clean_text, flags=re.MULTILINE)
                        clean_text = re.sub(r"```$", "", clean_text, flags=re.MULTILINE)
                        
                        # Find first { and last } to handle preamble/postscript
                        start_idx = clean_text.find('{')
                        end_idx = clean_text.rfind('}')
                        
                        if start_idx != -1 and end_idx != -1:
                            json_str = clean_text[start_idx:end_idx+1]
                        else:
                            json_str = clean_text
                        
                        data = json.loads(json_str)
                        itinerary = TravelItinerary(**data)
                        
                        # --- Display Results ---
                        st.header("Trip Summary")
                        st.success(itinerary.trip_summary)
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.subheader("✈️ Flight Option")
                            f = itinerary.flight_option
                            if f and f.flight_id:
                                st.write(f"**Airline:** {f.airline}")
                                st.write(f"**Flight ID:** {f.flight_id}")
                                st.write(f"**Dep:** {f.departure_time}")
                                st.write(f"**Arr:** {f.arrival_time}")
                                st.write(f"**Price:** ₹{f.price}")
                            else:
                                st.warning(f.message or "No flight details found.")
                                
                        with col2:
                            st.subheader("🏨 Hotel Recommendation")
                            h = itinerary.hotel_recommendation
                            if h and h.name:
                                st.write(f"**{h.name}** ({h.stars} ⭐)")
                                st.write(f"**Price/Night:** ₹{h.price_per_night}")
                                st.write(f"**City:** {h.city}")
                                if h.amenities:
                                    st.write(f"**Amenities:** {', '.join(h.amenities)}")
                            else:
                                st.warning(h.message or "No hotel details found.")
                        
                        st.divider()
                        st.subheader("📅 Day-wise Itinerary")
                        for day in itinerary.day_wise_itinerary:
                            with st.expander(f"Day {day.day}: {day.date}", expanded=True):
                                st.write(f"**Weather:** {day.weather_forecast}")
                                for act in day.activities:
                                    st.write(f"• {act}")
                                    
                        st.divider()
                        st.subheader("💰 Budget Breakdown")
                        st.info(itinerary.budget_breakdown)
                        
                        if itinerary.reasoning:
                            with st.expander("Agent's Reasoning"):
                                st.write(itinerary.reasoning)

                    except json.JSONDecodeError:
                        st.error("Failed to parse the agent's response as JSON.")
                        st.text_area("Raw Response", output_text, height=200)
                    except Exception as e:
                        st.error(f"Error processing itinerary: {e}")
                        st.text_area("Raw Response", output_text, height=200)
                            
                except Exception as e:
                    st.error(f"An error occurred during execution: {e}")
