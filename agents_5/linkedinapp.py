import json
import time
import random
from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeoutError

# ------------------ Load config ------------------
with open("config.json", "r") as f:
    config = json.load(f)

def human_sleep(min_time=0.8, max_time=2.5):
    time.sleep(random.uniform(min_time, max_time))

def get_config_value_by_label(label_text):
    label_map = {
        "Email address": "email",
        "Email": "email",
        "Phone": "phone",
        "Mobile phone number": "phone",
        "First Name": "first_name",
        "Last Name": "last_name",
        "Country": "country",
        "Country code": "country_code",
        "LinkedIn Profile": "linkedin_url",
        "GitHub": "github",
        "Years of experience": "years_experience",
        "Experience": "years_experience",
        "Cover Letter": "cover_letter",
        "Notice period": "notice_period",
        "Start Date": "start_date",
        "Start date": "start_date"
    }
    config_key = label_map.get(label_text.strip())
    if config_key and config_key in config:
        return config[config_key]
    return None

def fill_phone_number(page, phone_number):
    try:
        label = page.get_by_label("Mobile phone number", exact=True)
        label.fill(phone_number)
        print(f"Filled Mobile phone number with {phone_number}")
    except:
        try:
            label = page.get_by_label("Phone", exact=True)
            label.fill(phone_number)
            print(f"Filled Phone with {phone_number}")
        except:
            print("Phone input field not found.")

def get_job_name(page):
    try:
        job_name_element = page.query_selector('//h1[contains(@class,"t-24 t-bold")]//a[1]')
        return job_name_element.text_content().strip() if job_name_element else "Unknown Job"
    except:
        return "Unknown Job"

def handle_dropdowns(page):
    dropdowns = page.query_selector_all('button[aria-haspopup="listbox"]')
    for dropdown in dropdowns:
        try:
            dropdown.click()
            time.sleep(1)
            first_option = page.query_selector('div[role="listbox"] div[role="option"]')
            if first_option:
                first_option.click()
                print("✅ Selected dropdown option.")
            time.sleep(1)
        except:
            print("❌ Error handling dropdown.")

def handle_inputs_and_textareas(page):
    inputs = page.query_selector_all('input[type="text"], textarea')
    for element in inputs:
        try:
            label_element = element.evaluate_handle("node => node.closest('div').querySelector('label')")
            if label_element:
                label_text = label_element.evaluate("label => label.innerText")
                value = get_config_value_by_label(label_text)
                if value:
                    element.fill(value)
                    print(f"📝 Filled '{label_text}' with: {value}")
                    time.sleep(0.5)
        except Exception as e:
            print(f"❌ Failed to fill input/textarea: {e}")

def handle_checkboxes(page):
    checkboxes = page.query_selector_all('input[type="checkbox"]')
    for checkbox in checkboxes:
        try:
            if not checkbox.is_checked():
                checkbox.check()
                print("☑️ Checked a box.")
                time.sleep(0.5)
        except:
            print("❌ Couldn't check a box.")

def upload_resume(page, filepath=None):
    try:
        filepath = filepath or config.get("resume_path", "resume.pdf")
        file_input = page.query_selector('input[type="file"]')
        if file_input:
            file_input.set_input_files(filepath)
            print(f"📤 Resume uploaded: {filepath}")
    except:
        print("❌ Resume upload failed.")

def click_next_or_submit(page):
    try:
        next_btn = page.query_selector('button[aria-label*="Next"]')
        if next_btn:
            next_btn.click()
            print("➡️ Clicked Next.")
            return "next"

        submit_btn = page.query_selector('button[aria-label*="Submit application"]')
        if submit_btn:
            submit_btn.click()
            print("✅ Application submitted.")
            return "submit"

        print("🔚 No Next or Submit button.")
        return "done"
    except:
        print("❌ Error clicking button.")
        return "error"

def run_linkedin_job_apply():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=config.get("headless", False))
        context = browser.new_context()
        page = context.new_page()

        try:
            page.goto("https://www.linkedin.com/login")
            human_sleep()
            page.fill('input[name="session_key"]', config["email"])
            human_sleep()
            page.fill('input[name="session_password"]', config["password"])
            human_sleep()
            page.click('button[type="submit"]')
            human_sleep()
            page.wait_for_selector('a.global-nav__primary-link--active', timeout=0)
            print("Login was successful")

            page.goto("https://www.linkedin.com/jobs/")
            time.sleep(3)
            search_box = page.get_by_role("combobox", name="Search by title, skill, or")
            search_box.click()
            time.sleep(3)
            search_box.fill(config["search_term"])
            search_box.press("Enter")
            time.sleep(5)
            page.click("//button[@aria-label='Easy Apply filter.']")
            print("Filter applied successfully")
            time.sleep(3)

            current_page = 1
            job_counter = 0
            max_pages = config.get("max_pages", 10)

            while current_page <= max_pages:
                print(f"Navigating to page {current_page}")
                job_listings = page.query_selector_all('//div[contains(@class,"display-flex job-card-container")]')
                print(f"Jobs on page {current_page}: {len(job_listings)}")

                if not job_listings:
                    print("No jobs found. Exiting.")
                    break

                for job in job_listings:
                    job_counter += 1
                    print(f"Processing job {job_counter} on page {current_page}")
                    job.click()
                    time.sleep(2)

                    if page.query_selector('span.artdeco-inline-feedback__message:has-text("Applied")'):
                        print(f"Already applied to job: {get_job_name(page)}. Skipping.")
                        continue

                    try:
                        easy_apply_button = page.wait_for_selector('button.jobs-apply-button', timeout=5000)
                        easy_apply_button.click()
                    except PlaywrightTimeoutError:
                        print("No Easy Apply button found. Skipping.")
                        continue

                    time.sleep(3)

                    handle_inputs_and_textareas(page)
                    handle_dropdowns(page)
                    handle_checkboxes(page)
                    upload_resume(page)

                    while True:
                        result = click_next_or_submit(page)
                        if result in ["submit", "done", "error"]:
                            break
                        human_sleep(2, 3)

                    time.sleep(3)

                current_page += 1
                next_page_button = page.query_selector(f'button[aria-label="Page {current_page}"]')
                if next_page_button:
                    next_page_button.click()
                    time.sleep(5)
                else:
                    print("No more pages. Exiting.")
                    break

        except Exception as e:
            print("Script error:", e)
        finally:
            browser.close()

if __name__ == "__main__":
    run_linkedin_job_apply()